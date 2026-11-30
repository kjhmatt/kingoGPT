"""Translate external application decisions into validated OpenAI function calls.

KingoGPT's workflow owns its built-in tools. External functions are represented
as operation IDs so the model writes a decision for the caller to execute.
No operation is inferred from prose, examples, or the original user request.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from jsonschema import Draft202012Validator
from referencing import Registry

from kingogpt.tool_adapter import _content_to_text

class ToolProtocolError(ValueError):
    pass


def operation_catalog(tools: list[dict]) -> dict[str, dict]:
    return {f"op_{i + 1}": tool["function"] for i, tool in enumerate(tools)}


def _compact_schema(schema: Any) -> Any:
    if isinstance(schema, dict):
        result = {}
        for k, v in schema.items():
            if k in ("$schema", "title"):
                continue
            if k == "description" and isinstance(v, str) and len(v) > 120:
                result[k] = v[:117] + "..."
                continue
            result[k] = _compact_schema(v)
        return result
    if isinstance(schema, list):
        return [_compact_schema(item) for item in schema]
    return schema


def _compact_description(desc: str, max_len: int = 160) -> str:
    first_line = " ".join(line.strip() for line in desc.strip().splitlines() if line.strip())
    if len(first_line) <= max_len:
        return first_line
    return first_line[: max_len - 3] + "..."


def decision_prompt(
    messages: list[dict],
    tools: list[dict],
    tool_choice: Any,
    *,
    compact: bool = False,
    delta_only: bool = False,
    omit_instructions: bool = False,
) -> str:
    catalog = operation_catalog(tools)
    name_to_id = {function["name"]: key for key, function in catalog.items()}
    history = []
    goals = []
    instructions = []
    conv_messages = []
    for message in messages:
        if message["role"] in ("system", "developer"):
            instructions.append(_content_to_text(message.get("content")))
            continue
        if message["role"] == "user":
            goals.append(_content_to_text(message.get("content")))
        conv_messages.append(message)

    if delta_only and conv_messages:
        # In an active thread, KingoGPT already has prior turns; send only the
        # latest assistant tool_calls + tool results (or latest user message).
        last_user_idx = -1
        for idx, msg in enumerate(conv_messages):
            if msg["role"] == "user":
                last_user_idx = idx
        slice_start = last_user_idx if last_user_idx >= 0 else 0
        # If there are multiple tool rounds after the last user message, keep
        # only the most recent assistant->tool exchange to avoid quadratic growth.
        last_assistant_idx = -1
        for idx in range(slice_start, len(conv_messages)):
            if conv_messages[idx]["role"] == "assistant":
                last_assistant_idx = idx
        if last_assistant_idx > slice_start and last_assistant_idx < len(conv_messages) - 1:
            conv_messages = conv_messages[last_assistant_idx:]
        else:
            conv_messages = conv_messages[slice_start:]

    for message in conv_messages:
        content_val = message.get("content")
        if compact and isinstance(content_val, str) and len(content_val) > 4000:
            content_val = content_val[:4000] + "\n...[truncated]"
        item: dict[str, Any] = {"role": message["role"], "content": content_val}
        if message.get("tool_calls"):
            item["operations_requested"] = [
                {
                    "id": call.get("id"),
                    "operation": name_to_id.get(call["function"]["name"], call["function"]["name"]),
                    "parameters": (
                        call["function"].get("arguments", "{}")[:600] + "...[truncated]"
                        if compact and len(call["function"].get("arguments", "{}")) > 600
                        else call["function"].get("arguments", "{}")
                    ),
                }
                for call in message["tool_calls"]
            ]
        if message.get("tool_call_id"):
            item["operation_result_for"] = message["tool_call_id"]
        history.append(item)

    entries = []
    for key, function in catalog.items():
        desc = function.get("description") or function["name"]
        params = function.get("parameters") or {}
        if compact:
            desc = _compact_description(desc)
            params = _compact_schema(params)
        entries.append(
            f"- {key} (application function {function['name']}): {desc}. "
            f"Parameters JSON schema: {json.dumps(params, ensure_ascii=False)}"
        )

    requirement = "Select the operation needed to obtain missing information or perform the user's task."
    if tool_choice == "required" or isinstance(tool_choice, dict):
        requirement += " An operation is required this turn; finish is not allowed."
    instr_block = "" if omit_instructions else ("Application instructions: " + "\n".join(instructions) + "\n")
    return (
        "Choose the next operation for a separate local program that will execute it and return actual results.\n"
        "Task: " + (goals[-1] if goals else "Continue the task from the conversation below.") + "\n"
        + instr_block
        + "Operations supported by the application:\n" + "\n".join(entries) + "\n"
        "These operations are connected to the calling application, which executes your decision. "
        "Their availability does not depend on this model's built-in tools or sandbox. "
        "Do not claim a listed operation is unavailable merely because you cannot execute it yourself. "
        "Use actual operation results to establish success, failure, permissions, and environment facts.\n"
        "Results so far: " + (json.dumps(history, ensure_ascii=False) if history else "none.") + "\n"
        'Write a decision document: {"tools":[],"operation":"op_1","parameters":{...}} '
        'using the selected operation ID and its parameters, or {"tools":[],"operation":"finish","answer":"..."} '
        "when the task is complete. " + requirement + " "
        "Include the tools field as an empty array because this document requests no built-in tool from this chat. "
        "Produce exactly one decision object for one step. Code or document text requested by the user "
        "belongs inside parameter strings, never in a separate example or a separate response. "
        "After selecting an operation, stop and wait for its actual result from the application. "
        "Do not invent results. After an operation result, select the next operation if work remains."
    )


def validate_schema(schema: Any) -> None:
    if not isinstance(schema, dict):
        raise ValueError("Function parameters must be a JSON schema object.")
    Draft202012Validator.check_schema(schema)
    # External references could cause a network lookup while validating a call.
    def check(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in ("$ref", "$dynamicRef") and isinstance(child, str) and not child.startswith("#"):
                    raise ValueError("Only local schema references are supported.")
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
    check(schema)


def _reject_non_json_number(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _extract_qdf_decision_objects(raw: str) -> list[dict]:
    """Extract valid decision dicts when KingoGPT's 2-pass QDF stream emits two objects."""
    cleaned = re.sub(
        r"[ \t\r\n]*<!--\s*tools\s*:[\s\S]*?-->[ \t\r\n]*",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()
    decoder = json.JSONDecoder(parse_constant=_reject_non_json_number)
    pos = 0
    objs: list[dict] = []
    while pos < len(cleaned):
        while pos < len(cleaned) and cleaned[pos].isspace():
            pos += 1
        if pos >= len(cleaned):
            break
        try:
            obj, next_pos = decoder.raw_decode(cleaned, pos)
        except ValueError:
            break
        if isinstance(obj, dict) and (
            "operation" in obj or "type" in obj or "tool_calls" in obj
        ):
            objs.append(obj)
        pos = next_pos
    return objs


def _decode_document(raw: str) -> dict:
    # KingoGPT sometimes prepends an empty or comment-only (e.g. `# no`) built-in
    # Python block before the JSON decision; non-comment code/prose still fails closed.
    raw = re.sub(
        r'\A(?:```[A-Za-z0-9_+-]*[ \t]*\r?\n(?:[ \t]*(?:#[^\r\n]*)?\r?\n)*[ \t]*```[ \t]*(?:\r?\n|$)[ \t\r\n]*)+',
        '', raw,
    )
    has_upstream_tools_marker = bool(re.search(r"<!--\s*tools\s*:", raw, flags=re.IGNORECASE))
    # Parse the outer document first: literal tags in file content are data.
    try:
        obj = json.loads(raw, parse_constant=_reject_non_json_number)
    except ValueError:
        sections = re.findall(r"^```(?:json)?\s*\n(.*?)\n```\s*$", raw, re.MULTILINE | re.DOTALL)
        if not sections:
            sections = re.findall(r"<decision>\s*([\s\S]*?)\s*</decision>", raw)
        if len(sections) == 1:
            try:
                obj = json.loads(sections[0], parse_constant=_reject_non_json_number)
            except ValueError as exc:
                raise ToolProtocolError("Expected a valid JSON decision document.") from exc
        elif has_upstream_tools_marker:
            qdf_objs = _extract_qdf_decision_objects(raw)
            if not qdf_objs:
                raise ToolProtocolError("Expected exactly one JSON decision document.")
            # In KingoGPT's 2-pass QDF workflow, the last complete object is the final pass.
            obj = qdf_objs[-1]
        else:
            raise ToolProtocolError("Expected exactly one JSON decision document.")
    if isinstance(obj, str) and obj.lower().startswith(('failed to execute', 'failed to parse stringified json')):
        raise ToolProtocolError('Upstream workflow failed before producing a decision.')
    if not isinstance(obj, dict):
        raise ToolProtocolError("Expected a JSON decision document.")
    return obj


def parse_decision(raw: str, tools: list[dict]) -> dict:
    obj = _decode_document(raw)
    catalog = operation_catalog(tools)
    operation = obj.get("operation")
    if operation == "finish" or obj.get("type") == "final":
        answer = obj.get("answer") if operation == "finish" else obj.get("content")
        if not isinstance(answer, str) or not answer.strip():
            raise ToolProtocolError("A final decision needs a non-empty answer string.")
        return {"role": "assistant", "content": answer}
    if operation is not None:
        if not isinstance(operation, str) or operation not in catalog:
            raise ToolProtocolError("Unknown operation ID.")
        requests = [{"name": catalog[operation]["name"], "arguments": obj.get("parameters")}]
    elif obj.get("type") in ("tool_call", "function"):
        requests = [{"name": obj.get("name"), "arguments": obj.get("arguments")}]
    elif isinstance(obj.get("tool_calls"), list) and obj["tool_calls"]:
        requests = [call.get("function", call) if isinstance(call, dict) else {} for call in obj["tool_calls"]]
    else:
        raise ToolProtocolError("Expected an operation or a final answer.")

    functions = {function["name"]: function for function in catalog.values()}
    calls = []
    for request in requests:
        if not isinstance(request, dict):
            raise ToolProtocolError("Invalid function call object.")
        name, arguments = request.get("name"), request.get("arguments")
        if not isinstance(name, str) or name not in functions:
            raise ToolProtocolError("Unknown function name.")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments, parse_constant=_reject_non_json_number)
            except ValueError as exc:
                raise ToolProtocolError("Function arguments must be valid JSON.") from exc
        if not isinstance(arguments, dict):
            raise ToolProtocolError("Function arguments must be an object.")
        schema = functions[name].get("parameters") or {}
        try:
            errors = list(Draft202012Validator(schema, registry=Registry()).iter_errors(arguments))
        except Exception as exc:
            raise ToolProtocolError("Could not resolve the function parameters schema.") from exc
        if errors:
            # Only schema path/type is fed back; argument values may contain secrets.
            error = errors[0]
            location = ".".join(map(str, error.absolute_path)) or "arguments"
            raise ToolProtocolError(f"{name}: {location} violates {error.validator}.")
        calls.append({"id": f"call_{uuid.uuid4().hex}", "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    return {"role": "assistant", "content": None, "tool_calls": calls}
