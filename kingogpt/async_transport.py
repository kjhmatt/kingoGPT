"""Cancellable upstream HTTP streaming for the gateway (KingoGPT v2 M2 SSE + legacy SSE)."""

from __future__ import annotations

import json
from typing import Callable

import httpx

from kingogpt import api_solver
from kingogpt.exceptions import AuthenticationError, BackendError, UpstreamWorkflowError
from kingogpt.sse import aiter_events, decode_event, document


def _parse_m2_init_json(raw_bytes: bytes) -> tuple[int | None, int]:
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise BackendError("Upstream returned invalid JSON while initializing M2 query.") from exc
    if not isinstance(payload, dict):
        raise BackendError("Upstream M2 query response must be a JSON object.")
    code = payload.get("code")
    if str(code) == "00001":
        raise AuthenticationError("Upstream reported an expired session (00001).")
    if code is not None and str(code) != "200":
        raise BackendError("Upstream reported a failed M2 query initialization.")
    room_id, thread_id = api_solver.extract_identifiers(payload)
    if thread_id is None:
        raise BackendError("Upstream M2 query response did not include chat_threads_id.")
    return room_id, thread_id


async def _consume_sse_response(
    response: httpx.Response,
    *,
    initial_room_id: int | None,
    initial_thread_id: int | None,
    on_chunk: Callable | None,
    on_identifiers: Callable[[int | None, int | None], None] | None,
) -> str:
    if response.status_code in (401, 403):
        raise AuthenticationError(f"API request failed: HTTP {response.status_code}")
    response.raise_for_status()
    if "text/event-stream" not in response.headers.get("Content-Type", "").lower():
        raise BackendError("Expected text/event-stream from KingoGPT.")
    response.encoding = "utf-8"

    chunks: list[str] = []
    total_chars = 0
    completed = False
    resolved_room_id = initial_room_id
    resolved_thread_id = initial_thread_id

    async for event_type, raw in aiter_events(response.aiter_lines()):
        if raw.strip() == "[DONE]":
            completed = True
            break
        event = decode_event(event_type, raw)
        doc = document(event)
        ev_room_id, ev_thread_id = api_solver.extract_identifiers(event)
        if ev_room_id is not None or ev_thread_id is not None:
            resolved_room_id = ev_room_id or resolved_room_id
            resolved_thread_id = ev_thread_id or resolved_thread_id
            if on_identifiers is not None:
                on_identifiers(resolved_room_id, resolved_thread_id)
        if doc.get("event") == "check":
            continue
        chunk = api_solver.extract_stream_text(event)
        if chunk:
            if total_chars == 0 and chunk.lstrip().startswith('<div cls="error"'):
                raise UpstreamWorkflowError(f"Upstream workflow error marker: {chunk.strip()[:120]}")
            total_chars += len(chunk)
            if total_chars > 4_000_000:
                raise BackendError("Upstream response exceeds the size limit.")
            chunks.append(chunk)
            if on_chunk is not None:
                await on_chunk(chunk)
        if doc.get("is_sse_finished") is True:
            if doc.get("finish_reason") in ("length", "content_filter"):
                raise BackendError("Upstream stopped before a complete answer: " + doc["finish_reason"])
            completed = True
            break

    if not completed:
        raise BackendError("Upstream stream ended before its completion event; partial answer discarded.")
    if not chunks:
        raise BackendError("Upstream completed without a text answer.")
    return "".join(chunks)


async def upload_chat_files(
    client: httpx.AsyncClient,
    token: str,
    attachments: list[tuple[str, bytes, str]],
    *,
    model_id: int | None = None,
) -> list[dict]:
    if not attachments:
        return []
    multipart = [("files", (name, data, mime)) for name, data, mime in attachments]
    data_fields = {"modelId": str(model_id)} if model_id is not None else {}
    response = await client.post(
        api_solver.CHAT_FILES_UPLOAD_URL,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        files=multipart,
        data=data_fields,
    )
    if response.status_code in (401, 403):
        raise AuthenticationError(f"File upload failed: HTTP {response.status_code}")
    if response.status_code >= 400:
        raise BackendError(f"File upload failed: HTTP {response.status_code} {response.text[:300]}")
    payload = response.json()
    uploaded = payload.get("files")
    if not isinstance(uploaded, list):
        data_obj = payload.get("data")
        uploaded = data_obj.get("files") if isinstance(data_obj, dict) else None
    if not isinstance(uploaded, list):
        raise BackendError("File upload response did not contain a files list.")
    return uploaded


async def chat_via_api(
    token,
    user,
    prompt,
    args,
    *,
    instruction=None,
    chat_room_id=None,
    chat_thread_id=None,
    model_spec=None,
    reasoning_effort=None,
    attachments: list[tuple[str, bytes, str]] | None = None,
    on_chunk=None,
    on_identifiers: Callable[[int | None, int | None], None] | None = None,
) -> str:
    user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )
    post_headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json, text/event-stream",
        "User-Agent": user_agent,
    }
    timeout = httpx.Timeout(args.request_timeout, connect=10)
    resolved_room_id = chat_room_id
    resolved_thread_id = chat_thread_id

    async with httpx.AsyncClient(timeout=timeout) as client:
        model_id = getattr(model_spec, "model_id", None)
        uploaded_files = (
            await upload_chat_files(client, token, attachments, model_id=model_id)
            if attachments
            else None
        )
        payload = api_solver.build_payload(
            user,
            prompt,
            args,
            instruction=instruction,
            chat_room_id=chat_room_id,
            chat_thread_id=chat_thread_id,
            model_spec=model_spec,
            reasoning_effort=reasoning_effort,
            files=uploaded_files,
        )
        async with client.stream(
            "POST",
            api_solver.QUERY_URL,
            params={"site_name": api_solver.SITE_NAME},
            headers=post_headers,
            json=payload,
        ) as response:
            if response.status_code in (401, 403):
                raise AuthenticationError(f"API request failed: HTTP {response.status_code}")
            if response.status_code >= 400:
                body_bytes = await response.aread()
                snippet = body_bytes.decode("utf-8", errors="replace")[:300]
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    if response.status_code in (429, 500, 502, 503, 504) and not api_solver.should_reset_prompt_state(
                        f"HTTP {response.status_code} {snippet}"
                    ):
                        raise
                    raise BackendError(f"API request failed: HTTP {response.status_code} {snippet}") from exc

            content_type = response.headers.get("Content-Type", "").lower()
            if "text/event-stream" in content_type:
                return await _consume_sse_response(
                    response,
                    initial_room_id=resolved_room_id,
                    initial_thread_id=resolved_thread_id,
                    on_chunk=on_chunk,
                    on_identifiers=on_identifiers,
                )

            if "application/json" not in content_type:
                raise BackendError("Expected application/json or text/event-stream from KingoGPT.")

            raw_init = await response.aread()
            init_room_id, init_thread_id = _parse_m2_init_json(raw_init)
            resolved_room_id = init_room_id or resolved_room_id
            resolved_thread_id = init_thread_id or resolved_thread_id
            if on_identifiers is not None:
                on_identifiers(resolved_room_id, resolved_thread_id)

        sse_headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "text/event-stream",
            "User-Agent": user_agent,
        }
        stream_url = api_solver.M2_STREAM_URL.format(thread_id=resolved_thread_id)
        async with client.stream(
            "GET",
            stream_url,
            params={"site_name": api_solver.SITE_NAME},
            headers=sse_headers,
        ) as sse_response:
            return await _consume_sse_response(
                sse_response,
                initial_room_id=resolved_room_id,
                initial_thread_id=resolved_thread_id,
                on_chunk=on_chunk,
                on_identifiers=on_identifiers,
            )
