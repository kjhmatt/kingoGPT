"""Standalone OpenAI-compatible HTTP gateway for KingoGPT v2.

Supports individual KingoGPT v2 models (gpt-6.1-sol, gpt-6.1-terra, gpt-6-luna,
gpt-4.1, gpt-5.2, deep-research) and reuses a single KingoGPT chat thread per
server process run so repeated local script calls stay in one chat screen.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import ipaddress
import json
import logging
import mimetypes
import os
import re
import socket
import time
import threading
import uuid
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.parse import unquote, urlparse

from anyio import CancelScope
import httpx
import requests
from fastapi import FastAPI, File, Form, Header, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from kingogpt import api_solver
from kingogpt.exceptions import UpstreamWorkflowError
from kingogpt.models import (
    DEFAULT_MODEL_ID,
    ModelCatalog,
    ModelSpec,
    fetch_datahub_room_documents,
)
from kingogpt.tool_adapter import (
    _content_to_text,
    finish_reason_for_message,
    render_messages,
)
from kingogpt.tool_protocol import (
    ToolProtocolError,
    decision_prompt,
    parse_decision,
    validate_schema,
)


class CompletionProvider(Protocol):
    def complete(
        self,
        prompt: str,
        instruction: str | None = None,
        on_chunk: Callable[[str], None] | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class ServerSettings:
    model_id: str | None = None
    default_model: str = DEFAULT_MODEL_ID
    api_key: str | None = None
    token_cache: Path = Path("state/kingogpt_token_cache.json")
    token_config: Path = Path("state/kingogpt_config.json")
    profile_dir: Path = Path("state/kingogpt_chrome_profile")
    scenario_id: str = api_solver.DEFAULT_SCENARIO_ID
    chat_room_id: int | None = None
    reuse_chat_thread: bool = True
    request_timeout: int = 120
    token_refresh_timeout: int = 300
    max_concurrency: int = 1
    tool_attempts: int = 3

    @classmethod
    def from_env(cls) -> "ServerSettings":
        room_value = os.getenv("KINGOGPT_CHAT_ROOM_ID", "").strip()
        explicit_model = os.getenv("KINGOGPT_MODEL_ID", "").strip() or None
        default_model = os.getenv("KINGOGPT_DEFAULT_MODEL", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
        thread_mode = os.getenv("KINGOGPT_THREAD_MODE", "single").strip().lower()
        reuse_thread = thread_mode not in {"stateless", "none", "false", "0"}
        return cls(
            model_id=explicit_model,
            default_model=default_model,
            api_key=os.getenv("KINGOGPT_SERVER_API_KEY") or None,
            token_cache=Path(os.getenv("KINGOGPT_TOKEN_CACHE", "state/kingogpt_token_cache.json")),
            token_config=Path(os.getenv("KINGOGPT_TOKEN_CONFIG", "state/kingogpt_config.json")),
            profile_dir=Path(os.getenv("KINGOGPT_PROFILE_DIR", "state/kingogpt_chrome_profile")),
            scenario_id=os.getenv("KINGOGPT_SCENARIO_ID", api_solver.DEFAULT_SCENARIO_ID),
            chat_room_id=int(room_value) if room_value else None,
            reuse_chat_thread=reuse_thread,
            request_timeout=_positive_env_int("KINGOGPT_REQUEST_TIMEOUT", 120),
            token_refresh_timeout=_positive_env_int("KINGOGPT_TOKEN_REFRESH_TIMEOUT", 300),
            max_concurrency=_positive_env_int("KINGOGPT_MAX_CONCURRENCY", 1),
            tool_attempts=_positive_env_int("KINGOGPT_TOOL_ATTEMPTS", 3),
        )


def _extract_reasoning_effort(body: dict[str, Any]) -> str | None:
    effort = body.get("reasoning_effort")
    if isinstance(effort, str) and effort.strip():
        return effort.strip().lower()
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict):
        nested = reasoning.get("effort")
        if isinstance(nested, str) and nested.strip():
            return nested.strip().lower()
    return None


def _build_session_turn(
    messages: list[dict[str, Any]],
    *,
    has_existing_thread: bool,
    previous_instruction: str | None,
) -> tuple[str, str | None, str | None]:
    """Build (prompt_text, upstream_instruction, canonical_system_text) for a chat turn."""
    system_parts: list[str] = []
    conv_messages: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        if role in ("system", "developer"):
            text = _content_to_text(msg.get("content")).strip()
            if text:
                system_parts.append(text)
        else:
            conv_messages.append(msg)

    system_text = "\n\n".join(system_parts).strip() or None

    if not conv_messages:
        return system_text or "", None, system_text

    if not has_existing_thread:
        instruction = system_text
        if len(conv_messages) == 1 and conv_messages[0].get("role") == "user":
            prompt = _content_to_text(conv_messages[0].get("content")).strip()
        else:
            prompt = render_messages(conv_messages)
        return prompt, instruction, system_text

    instruction = system_text if (system_text and system_text != previous_instruction) else None
    last_assistant_idx = -1
    for idx, msg in enumerate(conv_messages):
        if msg.get("role") == "assistant":
            last_assistant_idx = idx

    delta_messages = conv_messages[last_assistant_idx + 1 :] if last_assistant_idx >= 0 else conv_messages
    if not delta_messages:
        delta_messages = [conv_messages[-1]]

    if len(delta_messages) == 1 and delta_messages[0].get("role") == "user":
        prompt = _content_to_text(delta_messages[0].get("content")).strip()
    else:
        prompt = render_messages(delta_messages)
    return prompt, instruction, system_text


def _build_tool_turn(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    tool_choice: Any,
    *,
    has_existing_thread: bool,
    previous_instruction: str | None,
) -> tuple[str, str | None, str | None]:
    system_parts = [
        _content_to_text(msg.get("content")).strip()
        for msg in messages
        if msg.get("role") in ("system", "developer") and _content_to_text(msg.get("content")).strip()
    ]
    system_text = "\n\n".join(system_parts).strip() or None
    if len(system_text or "") > 6000:
        compact_system = (system_text or "")[:6000] + "\n...[truncated]"
    else:
        compact_system = system_text
    eff_instruction = compact_system if (not has_existing_thread or system_text != previous_instruction) else None
    prompt = decision_prompt(
        messages,
        tools,
        tool_choice,
        compact=True,
        delta_only=has_existing_thread,
        omit_instructions=True,
    )
    return prompt, eff_instruction, system_text


class KingoGPTProvider:
    """Provider backed by KingoGPT v2 API with per-server-run chat thread reuse."""

    def __init__(self, settings: ServerSettings) -> None:
        self.settings = settings
        self.catalog = ModelCatalog(
            custom_alias_id=settings.model_id,
            custom_alias_target=settings.default_model,
        )
        self._auth_lock = threading.Lock()
        self._auth_state = None
        self._auth_time = 0.0
        self._catalog_synced = False

        # Per-server-run chat session state (never loaded from disk cache so each
        # server launch starts a fresh chat screen and reuses it until shutdown).
        self._session_lock = threading.Lock()
        self._session_room_id: int | None = settings.chat_room_id
        self._session_thread_id: int | None = None
        self._session_instruction: str | None = None

        self.args = argparse.Namespace(
            access_token=None,
            token_cache=str(settings.token_cache),
            token_config=str(settings.token_config),
            profile_dir=str(settings.profile_dir),
            token_refresh_timeout=settings.token_refresh_timeout,
            no_auto_refresh_token=False,
            chat_room_id=settings.chat_room_id,
            scenario_id=settings.scenario_id,
            request_timeout=settings.request_timeout,
            ignore_expiry=False,
            model=settings.default_model,
        )

    @property
    def active_chat_thread_id(self) -> int | None:
        with self._session_lock:
            return self._session_thread_id

    @property
    def active_chat_room_id(self) -> int | None:
        with self._session_lock:
            return self._session_room_id

    def reset_session(self) -> int | None:
        with self._session_lock:
            previous = self._session_thread_id
            self._session_thread_id = None
            self._session_instruction = None
            return previous

    def _record_session_identifiers(
        self,
        room_id: int | None,
        thread_id: int | None,
        system_text: str | None = None,
    ) -> None:
        if not self.settings.reuse_chat_thread:
            return
        with self._session_lock:
            if room_id is not None:
                self._session_room_id = int(room_id)
            if thread_id is not None:
                self._session_thread_id = int(thread_id)
            if system_text is not None:
                self._session_instruction = system_text

    def _maybe_sync_catalog(self, token: str, preferred_room_id: int | None) -> None:
        if self._catalog_synced or not isinstance(token, str) or token.count(".") != 2:
            return
        self._catalog_synced = True
        try:
            rooms = fetch_datahub_room_documents(token)
            self.catalog.update_from_datahub_rooms(
                rooms,
                preferred_room_id=preferred_room_id or api_solver.DEFAULT_CHAT_ROOM_ID,
            )
        except Exception as exc:
            logging.getLogger(__name__).debug("Datahub model sync skipped: %s", exc)

    def _credentials(self, rejected_token=None):
        with self._auth_lock:
            cached = self._auth_state
            if cached and (rejected_token is None or cached[1] != rejected_token):
                try:
                    api_solver.ensure_token_is_fresh(cached[1], ignore_expiry=False)
                    if time.monotonic() - self._auth_time < 60:
                        return cached
                except Exception:
                    pass
            if rejected_token is not None:
                cache = api_solver.refresh_token_cache(self.args)
                token = api_solver.resolve_access_token(self.args, cache)
                claims = api_solver.ensure_token_is_fresh(token, ignore_expiry=False)
                user = api_solver.fetch_user_profile(token)
                result = cache, token, claims, user
            else:
                result = api_solver.load_or_refresh_token(self.args)
            cache, token, claims, user = result
            if not user.get("id"):
                user = {**user, "id": claims.get("userId"), "userId": claims.get("userId")}
            self._auth_state = cache, token, claims, user
            self._auth_time = time.monotonic()

        room_hint = self.settings.chat_room_id or cache.get("chat_room_id") or api_solver.DEFAULT_CHAT_ROOM_ID
        self._maybe_sync_catalog(token, room_hint)
        return self._auth_state

    def _resolve_room_and_thread(
        self,
        cache: dict,
        model_spec: ModelSpec | None,
    ) -> tuple[int, int | None, str | None]:
        with self._session_lock:
            thread_id = self._session_thread_id if self.settings.reuse_chat_thread else None
            prev_instruction = self._session_instruction if thread_id is not None else None
            room_id = (
                self.settings.chat_room_id
                or self._session_room_id
                or (model_spec.chat_room_id if model_spec is not None else None)
                or cache.get("chat_room_id")
                or api_solver.DEFAULT_CHAT_ROOM_ID
            )
        return int(room_id), thread_id, prev_instruction

    def complete(
        self,
        prompt: str,
        instruction: str | None = None,
        on_chunk: Callable[[str], None] | None = None,
        *,
        model_spec: ModelSpec | None = None,
        reasoning_effort: str | None = None,
        raw_messages: list[dict[str, Any]] | None = None,
        has_tools: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        attachments: list[tuple[str, bytes, str]] | None = None,
    ) -> str:
        cache, token, _, user = self._credentials()
        emitted = False

        def emit(chunk):
            nonlocal emitted
            emitted = True
            if on_chunk is not None:
                on_chunk(chunk)

        refreshed = False
        thread_reset_done = False
        for attempt in range(3):
            room_id, thread_id, prev_instruction = self._resolve_room_and_thread(cache, model_spec)
            if raw_messages is not None and not has_tools:
                eff_prompt, eff_instruction, sys_text = _build_session_turn(
                    raw_messages,
                    has_existing_thread=(thread_id is not None),
                    previous_instruction=prev_instruction,
                )
            elif raw_messages is not None and has_tools and tools:
                eff_prompt, eff_instruction, sys_text = _build_tool_turn(
                    raw_messages,
                    tools,
                    tool_choice,
                    has_existing_thread=(thread_id is not None),
                    previous_instruction=prev_instruction,
                )
                retry_idx = prompt.find("\nThe application could not validate the previous decision:")
                if retry_idx >= 0:
                    eff_prompt = eff_prompt + prompt[retry_idx:]
            else:
                eff_prompt, eff_instruction, sys_text = prompt, instruction, instruction

            try:
                answer, resolved_room_id, resolved_thread_id = api_solver.chat_via_api(
                    token,
                    user,
                    eff_prompt,
                    self.args,
                    instruction=eff_instruction,
                    chat_room_id=room_id,
                    chat_thread_id=thread_id,
                    model_spec=model_spec,
                    reasoning_effort=reasoning_effort,
                    attachments=attachments,
                    on_chunk=emit,
                    verbose=False,
                )
                self._record_session_identifiers(
                    resolved_room_id or room_id,
                    resolved_thread_id or thread_id,
                    sys_text if not has_tools else None,
                )
                return answer
            except Exception as exc:
                if emitted or attempt == 2:
                    raise
                if not refreshed and api_solver.should_auto_refresh_token(exc):
                    cache, token, _, user = self._credentials(rejected_token=token)
                    refreshed = True
                    continue
                if (
                    thread_id is not None
                    and not thread_reset_done
                    and (
                        isinstance(exc, UpstreamWorkflowError)
                        or api_solver.should_reset_prompt_state(str(exc))
                    )
                ):
                    self.reset_session()
                    thread_reset_done = True
                    continue
                delay = _upstream_retry_delay(exc, attempt)
                if delay is None:
                    raise
                time.sleep(delay)

    async def complete_async(
        self,
        prompt: str,
        instruction: str | None = None,
        on_chunk: Callable[[str], Any] | None = None,
        *,
        model_spec: ModelSpec | None = None,
        reasoning_effort: str | None = None,
        raw_messages: list[dict[str, Any]] | None = None,
        has_tools: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        attachments: list[tuple[str, bytes, str]] | None = None,
    ) -> str:
        from kingogpt import async_transport

        cache, token, _, user = await asyncio.to_thread(self._credentials)
        emitted = False

        async def emit(chunk):
            nonlocal emitted
            emitted = True
            if on_chunk is not None:
                await on_chunk(chunk)

        refreshed = False
        thread_reset_done = False
        for attempt in range(3):
            room_id, thread_id, prev_instruction = self._resolve_room_and_thread(cache, model_spec)
            if raw_messages is not None and not has_tools:
                eff_prompt, eff_instruction, sys_text = _build_session_turn(
                    raw_messages,
                    has_existing_thread=(thread_id is not None),
                    previous_instruction=prev_instruction,
                )
            elif raw_messages is not None and has_tools and tools:
                eff_prompt, eff_instruction, sys_text = _build_tool_turn(
                    raw_messages,
                    tools,
                    tool_choice,
                    has_existing_thread=(thread_id is not None),
                    previous_instruction=prev_instruction,
                )
                retry_idx = prompt.find("\nThe application could not validate the previous decision:")
                if retry_idx >= 0:
                    eff_prompt = eff_prompt + prompt[retry_idx:]
            else:
                eff_prompt, eff_instruction, sys_text = prompt, instruction, instruction

            captured_ids: list[tuple[int | None, int | None]] = []

            def on_ids(r_id: int | None, t_id: int | None) -> None:
                captured_ids.append((r_id, t_id))

            call_kwargs: dict[str, Any] = {
                "instruction": eff_instruction,
                "chat_room_id": room_id,
                "on_chunk": emit,
            }
            if thread_id is not None:
                call_kwargs["chat_thread_id"] = thread_id
            if model_spec is not None:
                call_kwargs["model_spec"] = model_spec
            if reasoning_effort is not None:
                call_kwargs["reasoning_effort"] = reasoning_effort
            if attachments:
                call_kwargs["attachments"] = attachments
            if async_transport.chat_via_api.__module__ == "kingogpt.async_transport":
                call_kwargs["on_identifiers"] = on_ids

            try:
                answer = await async_transport.chat_via_api(
                    token,
                    user,
                    eff_prompt,
                    self.args,
                    **call_kwargs,
                )
                final_room = captured_ids[-1][0] if captured_ids else room_id
                final_thread = captured_ids[-1][1] if captured_ids else thread_id
                self._record_session_identifiers(
                    final_room,
                    final_thread,
                    sys_text if not has_tools else None,
                )
                return answer
            except Exception as exc:
                if emitted or attempt == 2:
                    raise
                if not refreshed and api_solver.should_auto_refresh_token(exc):
                    cache, token, _, user = await asyncio.to_thread(
                        self._credentials, rejected_token=token
                    )
                    refreshed = True
                    continue
                if (
                    thread_id is not None
                    and not thread_reset_done
                    and (
                        isinstance(exc, UpstreamWorkflowError)
                        or api_solver.should_reset_prompt_state(str(exc))
                    )
                ):
                    self.reset_session()
                    thread_reset_done = True
                    continue
                delay = _upstream_retry_delay(exc, attempt)
                if delay is None:
                    raise
                await asyncio.sleep(delay)

    def complete_prepared(
        self,
        prepared: dict[str, Any],
        on_chunk: Callable[[str], None] | None = None,
    ) -> str:
        return self.complete(
            prepared["prompt"],
            prepared["instruction"],
            on_chunk,
            model_spec=prepared.get("model_spec"),
            reasoning_effort=prepared.get("reasoning_effort"),
            raw_messages=prepared.get("raw_messages"),
            has_tools=bool(prepared.get("tools")),
            tools=prepared.get("tools"),
            tool_choice=prepared.get("tool_choice"),
            attachments=prepared.get("attachments"),
        )

    async def complete_prepared_async(
        self,
        prepared: dict[str, Any],
        on_chunk: Callable[[str], Any] | None = None,
    ) -> str:
        return await self.complete_async(
            prepared["prompt"],
            prepared["instruction"],
            on_chunk,
            model_spec=prepared.get("model_spec"),
            reasoning_effort=prepared.get("reasoning_effort"),
            raw_messages=prepared.get("raw_messages"),
            has_tools=bool(prepared.get("tools")),
            tools=prepared.get("tools"),
            tool_choice=prepared.get("tool_choice"),
            attachments=prepared.get("attachments"),
        )


def _upstream_retry_delay(exc, attempt):
    """Bounded retries before any output; never log credentials or request text."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status not in (429, 500, 502, 503, 504) and not isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            requests.exceptions.ConnectTimeout,
        ),
    ):
        return None
    delay = 2 ** (attempt + 1)
    if response is not None:
        try:
            retry_after = float(response.headers.get("Retry-After", "0"))
            if retry_after > 30:
                return None
            delay = max(delay, retry_after)
        except (TypeError, ValueError):
            pass
    logging.getLogger(__name__).warning(
        "KingoGPT upstream retry %s/2 before output: %s status=%s delay=%ss",
        attempt + 1,
        type(exc).__name__,
        status,
        delay,
    )
    return delay


class OpenAIAPIError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_type: str = "invalid_request_error",
        param: str | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.param = param
        self.code = code


class _ClosingStreamingResponse(StreamingResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with CancelScope(shield=True):
                await self.body_iterator.aclose()


def _catalog_for(settings: ServerSettings, provider: Any) -> ModelCatalog:
    existing = getattr(provider, "catalog", None)
    if isinstance(existing, ModelCatalog):
        return existing
    return ModelCatalog(
        custom_alias_id=settings.model_id,
        custom_alias_target=settings.default_model,
    )


def create_app(
    *,
    settings: ServerSettings | None = None,
    provider: CompletionProvider | None = None,
) -> FastAPI:
    settings = settings or ServerSettings.from_env()
    provider = provider or KingoGPTProvider(settings)
    catalog = _catalog_for(settings, provider)
    semaphore = asyncio.Semaphore(settings.max_concurrency)

    app = FastAPI(title="KingoGPT OpenAI-compatible API", version="0.3.0")
    app.state.settings = settings
    app.state.provider = provider
    app.state.catalog = catalog
    uploaded_file_store: dict[str, tuple[str, bytes, str]] = {}
    app.state.uploaded_files = uploaded_file_store

    @app.exception_handler(OpenAIAPIError)
    async def handle_openai_error(_request: Request, exc: OpenAIAPIError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=_error_payload(exc))

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        wrapped = OpenAIAPIError(
            f"KingoGPT upstream request failed: {exc}",
            status_code=502,
            error_type="server_error",
            code="upstream_error",
        )
        return JSONResponse(status_code=wrapped.status_code, content=_error_payload(wrapped))

    @app.get("/")
    @app.get("/health")
    @app.get("/v1/health")
    async def health(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        primary_model = settings.model_id or settings.default_model
        payload: dict[str, Any] = {
            "status": "ok",
            "model": primary_model,
        }
        active_tid = getattr(provider, "active_chat_thread_id", None)
        if active_tid is not None and _is_authorized_optional(settings, authorization):
            payload["active_chat_thread_id"] = active_tid
        return payload

    @app.post("/chat/reset")
    @app.post("/v1/chat/reset")
    async def reset_chat_session(
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _authorize(settings, authorization)
        reset_fn = getattr(provider, "reset_session", None)
        previous_tid = reset_fn() if callable(reset_fn) else None
        return {"status": "reset", "previous_chat_thread_id": previous_tid}

    @app.get("/models")
    @app.get("/v1/models")
    async def list_models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        _authorize(settings, authorization)
        if settings.model_id:
            # Preserve single-ID list behavior when explicitly pinned, followed by catalog models.
            ids = list(dict.fromkeys([settings.model_id, *catalog.list_ids()]))
        else:
            ids = catalog.list_ids()
        return {"object": "list", "data": [_model_object(mid) for mid in ids]}

    @app.get("/models/{model_id}")
    @app.get("/v1/models/{model_id}")
    async def retrieve_model(
        model_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _authorize(settings, authorization)
        spec = _validate_model(model_id, settings, catalog)
        return _model_object(spec.id)

    @app.post("/files")
    @app.post("/v1/files")
    async def upload_openai_file(
        file: UploadFile = File(...),
        purpose: str = Form("assistants"),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _authorize(settings, authorization)
        data = await file.read(MAX_ATTACHMENT_BYTES + 1)
        if len(data) > MAX_ATTACHMENT_BYTES:
            raise OpenAIAPIError("File exceeds 50MB limit.", param="file")
        filename = Path(file.filename or "upload.bin").name
        mime = file.content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        file_id = f"file-{uuid.uuid4().hex}"
        while len(uploaded_file_store) >= MAX_FILE_STORE_ITEMS:
            oldest_key = next(iter(uploaded_file_store))
            del uploaded_file_store[oldest_key]
        while sum(len(v[1]) for v in uploaded_file_store.values()) + len(data) > MAX_FILE_STORE_TOTAL_BYTES and uploaded_file_store:
            oldest_key = next(iter(uploaded_file_store))
            del uploaded_file_store[oldest_key]
        uploaded_file_store[file_id] = (filename, data, mime)
        return {
            "id": file_id,
            "object": "file",
            "bytes": len(data),
            "created_at": int(time.time()),
            "filename": filename,
            "purpose": purpose,
        }

    @app.post("/chat/completions")
    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _authorize(settings, authorization)
        body = await _json_body(request)
        prepared = _prepare_chat_request(body, settings, catalog, file_store=uploaded_file_store)
        if body.get("stream") is True:
            return _ClosingStreamingResponse(
                _stream_chat_completion(provider, semaphore, settings, prepared, body),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        raw, message = await _complete_message(provider, semaphore, settings, prepared)
        return _chat_completion_payload(
            model=prepared["resolved_model_id"],
            message=message,
            prompt=prepared["prompt"],
            raw=raw,
        )

    @app.post("/responses")
    @app.post("/v1/responses")
    async def responses(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> Any:
        _authorize(settings, authorization)
        body = await _json_body(request)
        chat_body = _responses_to_chat_request(body)
        prepared = _prepare_chat_request(chat_body, settings, catalog, file_store=uploaded_file_store)
        if body.get("stream") is True:
            return _ClosingStreamingResponse(
                _stream_response(provider, semaphore, settings, prepared, body),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        raw, message = await _complete_message(provider, semaphore, settings, prepared)
        return _response_payload(
            model=prepared["resolved_model_id"],
            message=message,
            prompt=prepared["prompt"],
            raw=raw,
            request_body=body,
        )

    return app


def _positive_env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be greater than zero")
    return value


def _is_authorized_optional(settings: ServerSettings, authorization: str | None) -> bool:
    if not settings.api_key:
        return True
    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    return bool(provided) and hmac.compare_digest(provided, settings.api_key)


def _authorize(settings: ServerSettings, authorization: str | None) -> None:
    if not settings.api_key:
        return
    if not _is_authorized_optional(settings, authorization):
        raise OpenAIAPIError(
            "Incorrect API key provided.",
            status_code=401,
            error_type="invalid_request_error",
            code="invalid_api_key",
        )


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise OpenAIAPIError("Invalid JSON body.") from exc
    if not isinstance(body, dict):
        raise OpenAIAPIError("Request body must be a JSON object.")
    return body


def _validate_model(
    model: Any,
    settings: ServerSettings,
    catalog: ModelCatalog | None = None,
) -> ModelSpec:
    active_catalog = catalog or ModelCatalog(
        custom_alias_id=settings.model_id,
        custom_alias_target=settings.default_model,
    )
    if settings.model_id is not None:
        # When settings.model_id was explicitly pinned (e.g. unit test fixture), only
        # accept that pinned ID or catalog models if not strictly testing model_id.
        if model == settings.model_id:
            return active_catalog.resolve(model)  # type: ignore[return-value]
    spec = active_catalog.resolve(model)
    if spec is None or (settings.model_id is not None and model != settings.model_id and spec.id not in active_catalog.list_ids()):
        supported = ", ".join(active_catalog.list_ids())
        raise OpenAIAPIError(
            f"The model `{model}` does not exist. Available models: {supported}",
            status_code=404,
            error_type="invalid_request_error",
            param="model",
            code="model_not_found",
        )
    return spec


def _validate_options(body):
    # Ignore unsupported client sampling/token options (max_tokens, temperature, etc.)
    # for seamless compatibility with standard OpenAI SDKs and tools.
    if body.get("n", 1) != 1:
        raise OpenAIAPIError("Only `n=1` is supported.", param="n")
    for name in ("stream", "parallel_tool_calls"):
        if name in body and not isinstance(body[name], bool):
            raise OpenAIAPIError(f"`{name}` must be a boolean.", param=name)
    options = body.get("stream_options")
    if options is not None:
        if not isinstance(options, dict):
            raise OpenAIAPIError("`stream_options` must be an object.", param="stream_options")
        for key, value in options.items():
            if key != "include_usage" or not isinstance(value, bool):
                raise OpenAIAPIError(
                    "Only boolean `include_usage` is supported.",
                    param=f"stream_options.{key}",
                )
    response_format = body.get("response_format")
    if response_format is not None and response_format != {"type": "text"}:
        raise OpenAIAPIError(
            "Only text output is supported; structured output is unavailable.",
            param="response_format",
        )
    text = body.get("text")
    if text is not None and text not in ({}, {"format": {"type": "text"}}):
        raise OpenAIAPIError("Only `text.format.type=text` is supported.", param="text")
    if body.get("background") not in (None, False):
        raise OpenAIAPIError("Background responses are not supported.", param="background")
    if body.get("truncation") not in (None, "disabled"):
        raise OpenAIAPIError("Automatic truncation is not supported.", param="truncation")


def _validate_message(message, param):
    roles = {"system", "developer", "user", "assistant", "tool"}
    if not isinstance(message, dict):
        raise OpenAIAPIError("Message must be an object.", param=param)
    role = message.get("role")
    if not isinstance(role, str) or role not in roles:
        raise OpenAIAPIError("Unsupported message role.", param=f"{param}.role")
    calls = message.get("tool_calls")
    if calls is not None:
        if role != "assistant" or not isinstance(calls, list) or not calls:
            raise OpenAIAPIError(
                "`tool_calls` must be a non-empty assistant call array.",
                param=f"{param}.tool_calls",
            )
        for index, call in enumerate(calls):
            function = call.get("function") if isinstance(call, dict) else None
            if (
                not isinstance(call, dict)
                or call.get("type") != "function"
                or not isinstance(call.get("id"), str)
                or not call["id"]
                or not isinstance(function, dict)
                or not isinstance(function.get("name"), str)
                or not function["name"]
                or not isinstance(function.get("arguments"), str)
            ):
                raise OpenAIAPIError("Invalid function call.", param=f"{param}.tool_calls.{index}")
    if role == "tool" and (not isinstance(message.get("tool_call_id"), str) or not message["tool_call_id"]):
        raise OpenAIAPIError("Tool results require `tool_call_id`.", param=f"{param}.tool_call_id")
    content = message.get("content")
    if isinstance(content, str) or (content is None and role == "assistant" and calls):
        return
    if not isinstance(content, list) or not content:
        raise OpenAIAPIError(
            "Content must be text or a non-empty array of text parts.",
            param=f"{param}.content",
        )
    for index, part in enumerate(content):
        if not isinstance(part, dict):
            raise OpenAIAPIError(
                "Content parts must be objects.",
                param=f"{param}.content.{index}",
            )
        part_type = part.get("type")
        if part_type in ("text", "input_text", "output_text") and isinstance(part.get("text"), str):
            continue
        if part_type == "image_url":
            img = part.get("image_url")
            url = img.get("url") if isinstance(img, dict) else img
            if isinstance(url, str) and url.strip():
                continue
            raise OpenAIAPIError("Invalid `image_url` part.", param=f"{param}.content.{index}")
        if part_type == "input_image":
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if isinstance(url, str) and url.strip():
                continue
            raise OpenAIAPIError("Invalid `input_image` part.", param=f"{param}.content.{index}")
        if part_type in ("file", "input_file"):
            file_obj = part.get("file") if isinstance(part.get("file"), dict) else part
            if any(
                isinstance(file_obj.get(k), str) and file_obj.get(k).strip()
                for k in ("file_data", "data", "file_id", "file_url", "url")
            ):
                continue
            raise OpenAIAPIError("Invalid `file` part.", param=f"{param}.content.{index}")
        raise OpenAIAPIError(
            "Unsupported content part; only text, image_url/input_image, and file/input_file are supported.",
            param=f"{param}.content.{index}",
        )


MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024
MAX_FILE_STORE_ITEMS = 32
MAX_FILE_STORE_TOTAL_BYTES = 200 * 1024 * 1024


def _validate_public_http_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise OpenAIAPIError("Attachment URL scheme is not allowed.")
    if parsed.username or parsed.password:
        raise OpenAIAPIError("Attachment URL credentials are not allowed.")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise OpenAIAPIError("Attachment URL host is not allowed.")
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None
    if ip_literal is not None:
        if (
            ip_literal.is_private
            or ip_literal.is_loopback
            or ip_literal.is_link_local
            or ip_literal.is_multicast
            or ip_literal.is_reserved
            or ip_literal.is_unspecified
            or not ip_literal.is_global
        ):
            raise OpenAIAPIError("Attachment URL target address is not allowed.")
        return

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise OpenAIAPIError("Attachment URL host could not be resolved.") from exc
    if not addr_infos:
        raise OpenAIAPIError("Attachment URL host is not allowed.")
    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_obj = ipaddress.ip_address(sockaddr[0].split("%")[0])
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
            or not ip_obj.is_global
        ):
            raise OpenAIAPIError("Attachment URL target address is not allowed.")


def _fetch_bounded_public_url(url: str, default_mime: str) -> tuple[bytes, str]:
    _validate_public_http_url(url)
    try:
        with requests.get(url, timeout=(5, 25), stream=True, allow_redirects=False) as resp:
            if 300 <= resp.status_code < 400:
                raise OpenAIAPIError("Attachment URL redirects are not allowed.")
            resp.raise_for_status()
            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_ATTACHMENT_BYTES:
                raise OpenAIAPIError("Attachment exceeds 50MB limit.")
            mime = (resp.headers.get("Content-Type") or default_mime).split(";")[0].strip() or default_mime
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_ATTACHMENT_BYTES:
                    raise OpenAIAPIError("Attachment exceeds 50MB limit.")
                chunks.append(chunk)
            return b"".join(chunks), mime
    except OpenAIAPIError:
        raise
    except requests.RequestException as exc:
        raise OpenAIAPIError(f"Failed to fetch attachment URL: {exc}") from exc


def _decode_data_url_or_base64(raw_value: str, default_name: str, default_mime: str) -> tuple[str, bytes, str]:
    val = raw_value.strip()
    if val.startswith("data:"):
        header, _, encoded = val.partition(",")
        mime = header[5:].split(";")[0].strip() or default_mime
        if ";base64" in header.lower():
            try:
                data = base64.b64decode(encoded)
            except ValueError as exc:
                raise OpenAIAPIError("Invalid base64 data URL payload.") from exc
        else:
            data = unquote(encoded).encode("utf-8")
        if len(data) > MAX_ATTACHMENT_BYTES:
            raise OpenAIAPIError("Attachment exceeds 50MB limit.")
        ext = mimetypes.guess_extension(mime) or Path(default_name).suffix or ".bin"
        name = default_name if Path(default_name).suffix else f"{default_name}{ext}"
        return name, data, mime
    if val.startswith(("http://", "https://")):
        data, mime = _fetch_bounded_public_url(val, default_mime)
        ext = mimetypes.guess_extension(mime) or Path(default_name).suffix or ".bin"
        url_name = Path(urlparse(val).path).name
        name = url_name if "." in url_name else (default_name if Path(default_name).suffix else f"{default_name}{ext}")
        return name, data, mime
    try:
        data = base64.b64decode(val)
    except ValueError as exc:
        raise OpenAIAPIError("Invalid base64 attachment payload.") from exc
    if len(data) > MAX_ATTACHMENT_BYTES:
        raise OpenAIAPIError("Attachment exceeds 50MB limit.")
    return default_name, data, default_mime


def _extract_attachments(
    messages: list[dict[str, Any]],
    file_store: dict[str, tuple[str, bytes, str]] | None = None,
) -> list[tuple[str, bytes, str]]:
    """Extract image/file attachments from the latest turn's user messages."""
    last_assistant_idx = -1
    for idx, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            last_assistant_idx = idx
    recent = messages[last_assistant_idx + 1 :] if last_assistant_idx >= 0 else messages

    attachments: list[tuple[str, bytes, str]] = []
    for msg in recent:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for idx, part in enumerate(content):
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in ("image_url", "input_image"):
                img = part.get("image_url")
                url = img.get("url") if isinstance(img, dict) else img
                if isinstance(url, str) and url.strip():
                    attachments.append(_decode_data_url_or_base64(url, f"image_{idx}.png", "image/png"))
            elif ptype in ("file", "input_file"):
                fobj = part.get("file") if isinstance(part.get("file"), dict) else part
                file_id = fobj.get("file_id")
                if isinstance(file_id, str) and file_store and file_id in file_store:
                    attachments.append(file_store[file_id])
                    continue
                filename = str(fobj.get("filename") or f"upload_{idx}.bin").strip()
                raw_data = fobj.get("file_data") or fobj.get("data") or fobj.get("file_url") or fobj.get("url")
                if isinstance(raw_data, str) and raw_data.strip():
                    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
                    attachments.append(_decode_data_url_or_base64(raw_data, filename, mime))
    return attachments


def _prepare_chat_request(
    body: dict[str, Any],
    settings: ServerSettings,
    catalog: ModelCatalog | None = None,
    *,
    file_store: dict[str, tuple[str, bytes, str]] | None = None,
) -> dict[str, Any]:
    spec = _validate_model(body.get("model"), settings, catalog)
    _validate_options(body)
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise OpenAIAPIError("`messages` must be a non-empty array.", param="messages")
    for index, message in enumerate(messages):
        _validate_message(message, f"messages.{index}")

    tools = _normalize_tools(body.get("tools"))
    tool_choice = body.get("tool_choice")
    if tool_choice == "none":
        tools = []
    elif isinstance(tool_choice, dict):
        function = tool_choice.get("function")
        if tool_choice.get("type") != "function" or not isinstance(function, dict):
            raise OpenAIAPIError("`tool_choice` must select a function object.", param="tool_choice")
        selected = function.get("name")
        if not isinstance(selected, str) or selected not in _tool_names(tools):
            raise OpenAIAPIError("`tool_choice` references an unknown function.", param="tool_choice")
        tools = [tool for tool in tools if (tool.get("function") or {}).get("name") == selected]
    elif tool_choice not in (None, "auto", "required"):
        raise OpenAIAPIError("Unsupported `tool_choice` value.", param="tool_choice")
    if tool_choice == "required" and not tools:
        raise OpenAIAPIError("`tool_choice=required` requires at least one tool.", param="tool_choice")

    attachments = _extract_attachments(messages, file_store=file_store)
    prompt_text = decision_prompt(messages, tools, tool_choice) if tools else render_messages(messages)
    if attachments and not prompt_text.strip():
        prompt_text = "Please analyze the attached file(s)."

    return {
        "prompt": prompt_text,
        "instruction": None,
        "raw_messages": messages,
        "attachments": attachments,
        "model_spec": spec,
        "resolved_model_id": spec.id,
        "reasoning_effort": _extract_reasoning_effort(body),
        "tools": tools,
        "tool_choice": tool_choice,
        "parallel_tool_calls": body.get("parallel_tool_calls", True),
    }


def _responses_to_chat_request(body: dict[str, Any]) -> dict[str, Any]:
    _validate_options(body)
    if body.get("previous_response_id") or body.get("conversation"):
        raise OpenAIAPIError(
            "Send the complete input history; server-side conversation storage is not supported.",
            param="previous_response_id" if body.get("previous_response_id") else "conversation",
        )
    model = body.get("model")
    input_value = body.get("input")
    if isinstance(input_value, str):
        messages: list[dict[str, Any]] = [{"role": "user", "content": input_value}]
    elif isinstance(input_value, list) and input_value:
        messages = []
        for index, item in enumerate(input_value):
            if not isinstance(item, dict):
                raise OpenAIAPIError(f"Invalid input item at index {index}.", param=f"input.{index}")
            item_type = item.get("type")
            if item_type in (None, "message") and isinstance(item.get("role"), str):
                messages.append({"role": item["role"], "content": item.get("content")})
            elif item_type == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": item.get("call_id") or item.get("id") or f"call_{index}",
                                "type": "function",
                                "function": {
                                    "name": item.get("name"),
                                    "arguments": item.get("arguments", "{}"),
                                },
                            }
                        ],
                    }
                )
            elif item_type == "function_call_output":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": item.get("output", ""),
                    }
                )
            else:
                raise OpenAIAPIError(
                    f"Unsupported input item type `{item_type}`.",
                    param=f"input.{index}.type",
                )
            _validate_message(messages[-1], f"input.{index}")
    else:
        raise OpenAIAPIError("`input` must be a string or non-empty array.", param="input")

    instructions = body.get("instructions")
    if instructions is not None and not isinstance(instructions, str):
        raise OpenAIAPIError("`instructions` must be a string.", param="instructions")
    if isinstance(instructions, str) and instructions:
        messages.insert(0, {"role": "system", "content": instructions})

    return {
        "model": model,
        "messages": messages,
        "tools": _responses_tools_to_chat_tools(body.get("tools")),
        "tool_choice": _responses_tool_choice(body.get("tool_choice")),
        "stream": body.get("stream", False),
        "parallel_tool_calls": body.get("parallel_tool_calls", True),
        "reasoning": body.get("reasoning"),
        "reasoning_effort": body.get("reasoning_effort"),
    }


def _responses_tools_to_chat_tools(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise OpenAIAPIError("`tools` must be an array.", param="tools")
    converted: list[dict[str, Any]] = []
    for index, tool in enumerate(value):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise OpenAIAPIError(
                "Only function tools are currently supported.",
                param=f"tools.{index}",
            )
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": tool.get("name"),
                    "description": tool.get("description"),
                    "parameters": tool.get("parameters") or {},
                    "strict": tool.get("strict"),
                },
            }
        )
    return converted


def _responses_tool_choice(value: Any) -> Any:
    if not isinstance(value, dict) or value.get("type") != "function":
        return value
    return {"type": "function", "function": {"name": value.get("name")}}


def _normalize_tools(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise OpenAIAPIError("`tools` must be an array.", param="tools")
    result: list[dict[str, Any]] = []
    for index, tool in enumerate(value):
        function = tool.get("function") if isinstance(tool, dict) else None
        if (
            not isinstance(tool, dict)
            or tool.get("type") != "function"
            or not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not function["name"]
        ):
            raise OpenAIAPIError(f"Invalid function tool at index {index}.", param=f"tools.{index}")
        try:
            validate_schema(function.get("parameters", {}))
        except Exception as exc:
            raise OpenAIAPIError(
                "Invalid function parameters schema (only local references are supported).",
                param=f"tools.{index}.function.parameters",
            ) from exc
        if function["name"] in _tool_names(result):
            raise OpenAIAPIError("Duplicate function name.", param=f"tools.{index}.function.name")
        result.append(tool)
    return result


def _tool_names(tools: list[dict[str, Any]]) -> set[str]:
    return {(tool.get("function") or {}).get("name") for tool in tools}


def _message_from_raw(raw: str, tools: list[dict[str, Any]], *, tool_choice: Any = None) -> dict[str, Any]:
    if not tools:
        return {"role": "assistant", "content": _clean_upstream_text(raw)}
    decision = _strip_trailing_tool_metadata(raw)
    message = parse_decision(decision.strip(), tools)
    if isinstance(message.get("content"), str):
        message["content"] = _strip_trailing_tool_metadata(message["content"])
    return message


def _strip_trailing_tool_metadata(text: str) -> str:
    return re.sub(r"\s*<!--\s*tools\s*:(?:(?!-->)[\s\S])*-->\s*$", "", text, flags=re.IGNORECASE)


async def _invoke_provider(
    provider: Any,
    prompt: str,
    instruction: str | None,
    on_chunk: Callable[[str], Any] | None = None,
    *,
    prepared: dict[str, Any] | None = None,
):
    if prepared is not None and callable(getattr(provider, "complete_prepared_async", None)):
        effective = {**prepared, "prompt": prompt, "instruction": instruction}
        return await provider.complete_prepared_async(effective, on_chunk)

    if callable(getattr(provider, "complete_async", None)):
        return await provider.complete_async(prompt, instruction, on_chunk)

    loop = asyncio.get_running_loop()
    stopped = threading.Event()

    def emit(chunk):
        if stopped.is_set():
            raise InterruptedError("Client disconnected.")
        future = asyncio.run_coroutine_threadsafe(on_chunk(chunk), loop)
        while True:
            try:
                return future.result(timeout=0.1)
            except FutureTimeoutError:
                if stopped.is_set():
                    future.cancel()
                    raise InterruptedError("Client disconnected.")

    sync_emit = emit if on_chunk is not None else None
    if prepared is not None and callable(getattr(provider, "complete_prepared", None)):
        effective = {**prepared, "prompt": prompt, "instruction": instruction}
        worker = asyncio.create_task(
            asyncio.to_thread(provider.complete_prepared, effective, sync_emit)
        )
    else:
        worker = asyncio.create_task(
            asyncio.to_thread(provider.complete, prompt, instruction, sync_emit)
        )
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        stopped.set()
        with suppress(Exception):
            await worker
        raise


def _start_stream(provider, semaphore, prepared):
    queue = asyncio.Queue(maxsize=16)

    async def emit(chunk):
        await queue.put(("chunk", chunk))

    async def run():
        try:
            async with semaphore:
                raw = await _invoke_provider(
                    provider,
                    prepared["prompt"],
                    prepared["instruction"],
                    emit,
                    prepared=prepared,
                )
            await queue.put(("done", raw))
        except Exception as exc:
            await queue.put(("error", exc))

    return queue, asyncio.create_task(run())


async def _stop_stream(task):
    if task is not None:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def _complete_message(provider, semaphore, settings, prepared):
    """Retry invalid decisions, never synthesize actions from failed prose."""
    prompt = prepared["prompt"]
    attempts = settings.tool_attempts if prepared["tools"] else 1
    for attempt in range(attempts):
        async with semaphore:
            raw = await _invoke_provider(
                provider,
                prompt,
                prepared["instruction"],
                prepared=prepared,
            )
        try:
            message = _message_from_raw(raw, prepared["tools"], tool_choice=prepared["tool_choice"])
            _enforce_tool_choice(message, prepared["tool_choice"])
            if prepared.get("parallel_tool_calls") is False and len(message.get("tool_calls", [])) > 1:
                raise ToolProtocolError("Choose exactly one operation this turn.")
            return raw, message
        except (ToolProtocolError, OpenAIAPIError) as exc:
            logging.getLogger(__name__).warning(
                "KingoGPT decision rejected attempt=%s/%s response_chars=%s reason=%s",
                attempt + 1,
                attempts,
                len(raw),
                exc,
            )
            if attempt + 1 == attempts:
                raise OpenAIAPIError(
                    f"The upstream model did not return a valid decision after {attempts} attempts: {exc}",
                    status_code=502,
                    error_type="server_error",
                    code="tool_call_failed",
                ) from exc
            prompt = prepared["prompt"] + (
                "\nThe application could not validate the previous decision: "
                + str(exc)
                + "\nPrevious response (quoted data): "
                + json.dumps(raw[:2000], ensure_ascii=False)
                + '\nWrap a single corrected JSON decision document in <decision>{"tools":[],"operation":...}</decision> '
                '(starting with <decision> avoids upstream JSON parser truncation on large payloads). '
                "No operation has been executed by this request."
            )


def _enforce_tool_choice(message: dict[str, Any], tool_choice: Any) -> None:
    if tool_choice != "required" and not isinstance(tool_choice, dict):
        return
    if message.get("tool_calls"):
        return
    raise OpenAIAPIError(
        "The upstream model did not produce the required function call.",
        status_code=502,
        error_type="server_error",
        param="tool_choice",
        code="tool_call_failed",
    )


_TOOLS_COMMENT = re.compile(r"\s*<!--\s*tools\s*:[\s\S]*?-->\s*", re.IGNORECASE)
_TOOLS_COMMENT_START = re.compile(r"<!--\s*tools\s*:", re.IGNORECASE)


def _clean_upstream_text(text: Any) -> str:
    return _TOOLS_COMMENT.sub("", text if isinstance(text, str) else str(text or "")).rstrip()


class _StreamingTextCleaner:
    """Remove upstream-only markers even when split across SSE chunks."""

    def __init__(self) -> None:
        self.buffer = ""

    def feed(self, chunk: str, *, final: bool = False) -> str:
        self.buffer += chunk
        self.buffer = _TOOLS_COMMENT.sub("", self.buffer)
        if final:
            output = self.buffer.rstrip()
            self.buffer = ""
            return output
        starts = list(_TOOLS_COMMENT_START.finditer(self.buffer))
        if starts:
            marker_start = starts[-1].start()
            output = self.buffer[:marker_start]
            self.buffer = self.buffer[marker_start:]
            return output
        if len(self.buffer) <= 16:
            return ""
        output = self.buffer[:-16]
        self.buffer = self.buffer[-16:]
        return output


def _chat_completion_payload(
    *,
    model: str,
    message: dict[str, Any],
    prompt: str,
    raw: str,
) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason_for_message(message),
            }
        ],
        "usage": _usage(prompt, raw),
        "system_fingerprint": "kingogpt-gateway",
    }


async def _stream_chat_completion(
    provider: CompletionProvider,
    semaphore: asyncio.Semaphore,
    settings: ServerSettings,
    prepared: dict[str, Any],
    body: dict[str, Any],
):
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    model_name = prepared.get("resolved_model_id") or settings.model_id or settings.default_model

    def event(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}],
            "system_fingerprint": "kingogpt-gateway",
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    yield event({"role": "assistant", "content": ""})
    tools = prepared["tools"]
    task = None

    try:
        if tools:
            raw, message = await _complete_message(provider, semaphore, settings, prepared)
            if message.get("tool_calls"):
                for index, call in enumerate(message["tool_calls"]):
                    yield event(
                        {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": call["id"],
                                    "type": "function",
                                    "function": call["function"],
                                }
                            ]
                        }
                    )
                yield event({}, "tool_calls")
            else:
                yield event({"content": message.get("content") or ""})
                yield event({}, "stop")
        else:
            queue, task = _start_stream(provider, semaphore, prepared)
            cleaner = _StreamingTextCleaner()
            raw = ""
            while True:
                kind, value = await queue.get()
                if kind == "chunk":
                    cleaned = cleaner.feed(value)
                    if cleaned:
                        raw += cleaned
                        yield event({"content": cleaned})
                elif kind == "done":
                    cleaned = cleaner.feed("", final=True)
                    if cleaned:
                        raw += cleaned
                        yield event({"content": cleaned})
                    if not raw and value:
                        raw = _clean_upstream_text(value)
                        if raw:
                            yield event({"content": raw})
                    break
                else:
                    raise value
            await task
            yield event({}, "stop")

        if (body.get("stream_options") or {}).get("include_usage"):
            usage_payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [],
                "usage": _usage(prepared["prompt"], raw),
            }
            yield f"data: {json.dumps(usage_payload, ensure_ascii=False)}\n\n"
    except Exception as exc:
        error = (
            exc
            if isinstance(exc, OpenAIAPIError)
            else OpenAIAPIError(
                f"KingoGPT upstream request failed: {exc}",
                status_code=502,
                error_type="server_error",
                code="upstream_error",
            )
        )
        yield f"data: {json.dumps(_error_payload(error), ensure_ascii=False)}\n\n"
    finally:
        await _stop_stream(task)
    yield "data: [DONE]\n\n"


def _response_payload(
    *,
    model: str,
    message: dict[str, Any],
    prompt: str,
    raw: str,
    request_body: dict[str, Any],
    response_id: str | None = None,
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if message.get("tool_calls"):
        for call in message["tool_calls"]:
            output.append(
                {
                    "id": f"fc_{uuid.uuid4().hex}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call["id"],
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
    else:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": message.get("content") or "",
                        "annotations": [],
                        "logprobs": [],
                    }
                ],
            }
        )
    usage = _usage(prompt, raw)
    return {
        "id": response_id or f"resp_{uuid.uuid4().hex}",
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "background": False,
        "error": None,
        "incomplete_details": None,
        "instructions": request_body.get("instructions"),
        "max_output_tokens": request_body.get("max_output_tokens"),
        "model": model,
        "output": output,
        "parallel_tool_calls": bool(request_body.get("parallel_tool_calls", True)),
        "previous_response_id": request_body.get("previous_response_id"),
        "reasoning": request_body.get("reasoning"),
        "store": False,
        "temperature": request_body.get("temperature"),
        "text": request_body.get("text") or {"format": {"type": "text"}},
        "tool_choice": request_body.get("tool_choice") or "auto",
        "tools": request_body.get("tools") or [],
        "top_p": request_body.get("top_p"),
        "truncation": request_body.get("truncation") or "disabled",
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": usage["completion_tokens"],
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": usage["total_tokens"],
        },
        "user": request_body.get("user"),
        "metadata": request_body.get("metadata") or {},
    }


async def _stream_response(
    provider: CompletionProvider,
    semaphore: asyncio.Semaphore,
    settings: ServerSettings,
    prepared: dict[str, Any],
    body: dict[str, Any],
):
    response_id = f"resp_{uuid.uuid4().hex}"
    sequence = 0
    model_name = prepared.get("resolved_model_id") or settings.model_id or settings.default_model

    def sse(event_type: str, payload: dict[str, Any]) -> str:
        nonlocal sequence
        event = {"type": event_type, "sequence_number": sequence, **payload}
        sequence += 1
        return f"event: {event_type}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"

    initial = {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": model_name,
        "output": [],
        "error": None,
    }
    yield sse("response.created", {"response": initial})
    tools = prepared["tools"]
    raw = ""
    task = None

    try:
        if tools:
            raw, message = await _complete_message(provider, semaphore, settings, prepared)
            completed = _response_payload(
                model=model_name,
                message=message,
                prompt=prepared["prompt"],
                raw=raw,
                request_body=body,
                response_id=response_id,
            )
            for output_index, item in enumerate(completed["output"]):
                yield sse(
                    "response.output_item.added",
                    {
                        "output_index": output_index,
                        "item": {
                            **item,
                            "status": "in_progress",
                            **({"arguments": ""} if item["type"] == "function_call" else {"content": []}),
                        },
                    },
                )
                if item["type"] == "function_call":
                    yield sse(
                        "response.function_call_arguments.delta",
                        {
                            "item_id": item["id"],
                            "output_index": output_index,
                            "delta": item["arguments"],
                        },
                    )
                    yield sse(
                        "response.function_call_arguments.done",
                        {
                            "item_id": item["id"],
                            "output_index": output_index,
                            "arguments": item["arguments"],
                        },
                    )
                else:
                    part = item["content"][0]
                    base = {"item_id": item["id"], "output_index": output_index, "content_index": 0}
                    yield sse("response.content_part.added", {**base, "part": {**part, "text": ""}})
                    yield sse("response.output_text.delta", {**base, "delta": part["text"], "logprobs": []})
                    yield sse("response.output_text.done", {**base, "text": part["text"], "logprobs": []})
                    yield sse("response.content_part.done", {**base, "part": part})
                yield sse("response.output_item.done", {"output_index": output_index, "item": item})
        else:
            item_id = f"msg_{uuid.uuid4().hex}"
            in_progress_item = {
                "id": item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            yield sse("response.output_item.added", {"output_index": 0, "item": in_progress_item})
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
            yield sse(
                "response.content_part.added",
                {"item_id": item_id, "output_index": 0, "content_index": 0, "part": part},
            )
            queue, task = _start_stream(provider, semaphore, prepared)
            cleaner = _StreamingTextCleaner()
            while True:
                kind, value = await queue.get()
                if kind == "chunk":
                    cleaned = cleaner.feed(value)
                    if cleaned:
                        raw += cleaned
                        yield sse(
                            "response.output_text.delta",
                            {
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": cleaned,
                                "logprobs": [],
                            },
                        )
                elif kind == "done":
                    cleaned = cleaner.feed("", final=True)
                    if cleaned:
                        raw += cleaned
                        yield sse(
                            "response.output_text.delta",
                            {
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": cleaned,
                                "logprobs": [],
                            },
                        )
                    if not raw and value:
                        raw = _clean_upstream_text(value)
                        if raw:
                            yield sse(
                                "response.output_text.delta",
                                {
                                    "item_id": item_id,
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": raw,
                                    "logprobs": [],
                                },
                            )
                    break
                else:
                    raise value
            await task
            message = {"role": "assistant", "content": raw}
            completed = _response_payload(
                model=model_name,
                message=message,
                prompt=prepared["prompt"],
                raw=raw,
                request_body=body,
                response_id=response_id,
            )
            final_item = completed["output"][0]
            final_item["id"] = item_id
            yield sse(
                "response.output_text.done",
                {
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "text": raw,
                    "logprobs": [],
                },
            )
            yield sse(
                "response.content_part.done",
                {
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "part": final_item["content"][0],
                },
            )
            yield sse("response.output_item.done", {"output_index": 0, "item": final_item})

        yield sse("response.completed", {"response": completed})
    except Exception as exc:
        error = {
            "code": exc.code if isinstance(exc, OpenAIAPIError) else "upstream_error",
            "message": f"KingoGPT upstream request failed: {exc}",
            "param": None,
            "type": "server_error",
        }
        yield sse("error", {"error": error})
    finally:
        await _stop_stream(task)


def _usage(prompt: str, completion: str) -> dict[str, int]:
    prompt_tokens = _estimated_tokens(prompt)
    completion_tokens = _estimated_tokens(completion)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _estimated_tokens(text: str) -> int:
    return 0 if not text else max(1, (len(text) + 3) // 4)


def _model_object(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": "kingogpt",
    }


def _error_payload(exc: OpenAIAPIError) -> dict[str, Any]:
    return {
        "error": {
            "message": str(exc),
            "type": exc.error_type,
            "param": exc.param,
            "code": exc.code,
        }
    }


app = create_app()


def _build_log_config() -> dict[str, Any]:
    import copy
    import uvicorn.config

    config = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    config["formatters"]["default"]["fmt"] = "%(asctime)s | %(levelprefix)s %(message)s"
    config["formatters"]["default"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    config["formatters"]["access"]["fmt"] = (
        '%(asctime)s | %(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s'
    )
    config["formatters"]["access"]["datefmt"] = "%Y-%m-%d %H:%M:%S"
    return config


def _load_runtime_api_key() -> str | None:
    api_key = (os.getenv("KINGOGPT_SERVER_API_KEY") or "").strip()
    if not api_key:
        key_file = Path(os.getenv("KINGOGPT_API_KEY_FILE", "state/api_key.txt"))
        if key_file.exists():
            api_key = key_file.read_text(encoding="utf-8").strip()
            if api_key:
                os.environ["KINGOGPT_SERVER_API_KEY"] = api_key
    return api_key or None


def main() -> None:
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    api_key = _load_runtime_api_key()
    allow_no_auth = os.getenv("KINGOGPT_ALLOW_NO_AUTH", "").strip().lower() in {"1", "true", "yes"}
    if not allow_no_auth and (not api_key or api_key == "change-this-secret"):
        raise SystemExit(
            "[!] Refusing to start without KINGOGPT_SERVER_API_KEY or state/api_key.txt "
            "(run set_apikey script first, or set KINGOGPT_ALLOW_NO_AUTH=1 for local testing)."
        )

    uvicorn.run(
        create_app,
        factory=True,
        host=os.getenv("KINGOGPT_SERVER_HOST", "127.0.0.1"),
        port=int(os.getenv("KINGOGPT_SERVER_PORT", "8000")),
        workers=1,
        log_config=_build_log_config(),
    )


if __name__ == "__main__":
    main()
