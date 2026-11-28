"""Model catalog, alias resolution, and KingoGPT v2 Datahub discovery."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import requests

DATAHUB_ROOMS_LIST_URL = "https://kingogpt.skku.edu/v2/datahub/chats/rooms/list"
DEFAULT_CHAT_ROOM_ID = 14
DEFAULT_SCENARIO_ID = "robi-gpt-dev:workflow_c0hfnXS236g4FKO"
DEFAULT_MODEL_ID = "gpt-6.1-sol"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    provider: str
    model_name: str
    deployment_name: str
    model_id: int | None = None
    reasoning: bool = False
    chat_room_id: int = DEFAULT_CHAT_ROOM_ID
    scenario_id: str = DEFAULT_SCENARIO_ID
    aliases: tuple[str, ...] = ()

    def to_model_config(self, reasoning_effort: str | None = None) -> dict[str, Any]:
        config: dict[str, Any] = {
            "provider": self.provider,
            "model_name": self.model_name,
            "deployment_name": self.deployment_name,
        }
        if self.reasoning and reasoning_effort:
            effort = reasoning_effort.strip().lower()
            if effort in {"none", "low", "medium", "high"}:
                config["reasoning_effort"] = effort
        return config


DEFAULT_MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="gpt-6.1-sol",
        provider="azure",
        model_name="gpt-6.1-sol",
        deployment_name="gpt-6.1-sol",
        model_id=19,
        reasoning=True,
        aliases=(
            "6.1-sol",
            "6.1sol",
            "sol",
            "gpt-6.1 sol",
            "6.1 sol",
            "gpt-6.2-sol",
            "6.2-sol",
            "gpt-6.2 sol",
            "6.2 sol",
        ),
    ),
    ModelSpec(
        id="gpt-6.1-terra",
        provider="azure",
        model_name="gpt-6.1-terra",
        deployment_name="gpt-6.1-terra",
        model_id=18,
        reasoning=True,
        aliases=(
            "6.1-terra",
            "6.1terra",
            "terra",
            "gpt-6.1 terra",
            "6.1 terra",
            "gpt-6.2-terra",
            "6.2-terra",
            "gpt-6.2 terra",
            "6.2 terra",
        ),
    ),
    ModelSpec(
        id="gpt-6-luna",
        provider="azure",
        model_name="gpt-6-luna",
        deployment_name="gpt-6-luna",
        model_id=16,
        reasoning=True,
        aliases=(
            "6-luna",
            "6luna",
            "luna",
            "gpt-6 luna",
            "gpt-6.1-luna",
            "6.1-luna",
            "gpt-6.1 luna",
            "6.1 luna",
            "gpt-6.2-luna",
            "6.2-luna",
            "gpt-6.2 luna",
            "6.2 luna",
        ),
    ),
    ModelSpec(
        id="gpt-4.1",
        provider="azure",
        model_name="gpt-4.1",
        deployment_name="gpt-4.1-gs-2025-04-14",
        model_id=3,
        reasoning=True,
        aliases=(
            "4.1",
            "gpt4.1",
            "gpt 4.1",
            "gpt-4.1-gs-2025-04-14",
        ),
    ),
    ModelSpec(
        id="gpt-5.2",
        provider="azure",
        model_name="gpt-5.2",
        deployment_name="gpt-5.2-gs-2025-12-11",
        reasoning=False,
        aliases=(
            "5.2",
            "gpt5.2",
            "gpt 5.2",
            "gpt-5.2-gs-2025-12-11",
        ),
    ),
    ModelSpec(
        id="deep-research",
        provider="azure",
        model_name="Deep Research",
        deployment_name="o3-deep-research-gs-2025-06-26",
        reasoning=False,
        aliases=(
            "deep research",
            "deep_research",
            "o3-deep-research",
            "o3-deep-research-gs-2025-06-26",
        ),
    ),
)


def _normalize_key(value: str) -> str:
    cleaned = re.sub(r"[\s_]+", "-", value.strip().lower())
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned


def _canonical_id_for_name(raw_name: str) -> str:
    norm = _normalize_key(raw_name)
    if norm == "deep-research":
        return "deep-research"
    return raw_name.strip()


class ModelCatalog:
    """Thread-safe lookup for KingoGPT v2 models and user-friendly aliases."""

    def __init__(
        self,
        specs: tuple[ModelSpec, ...] | list[ModelSpec] = DEFAULT_MODEL_SPECS,
        *,
        custom_alias_id: str | None = None,
        custom_alias_target: str = DEFAULT_MODEL_ID,
    ) -> None:
        self._by_id: dict[str, ModelSpec] = {}
        self._by_key: dict[str, ModelSpec] = {}
        for spec in specs:
            self.register(spec)
        self._custom_alias_id: str | None = None
        if custom_alias_id and custom_alias_id.strip():
            alias_id = custom_alias_id.strip()
            target = self.resolve(custom_alias_target) or next(iter(self._by_id.values()))
            self._custom_alias_id = alias_id
            if alias_id not in self._by_id:
                alias_spec = ModelSpec(
                    id=alias_id,
                    provider=target.provider,
                    model_name=target.model_name,
                    deployment_name=target.deployment_name,
                    model_id=target.model_id,
                    reasoning=target.reasoning,
                    chat_room_id=target.chat_room_id,
                    scenario_id=target.scenario_id,
                )
                self._by_id[alias_id] = alias_spec
                self._by_key[_normalize_key(alias_id)] = alias_spec

    def register(self, spec: ModelSpec) -> None:
        existing = self._by_id.get(spec.id)
        merged_aliases = tuple(dict.fromkeys([*(existing.aliases if existing else ()), *spec.aliases]))
        merged = ModelSpec(
            id=spec.id,
            provider=spec.provider,
            model_name=spec.model_name,
            deployment_name=spec.deployment_name,
            model_id=spec.model_id if spec.model_id is not None else (existing.model_id if existing else None),
            reasoning=spec.reasoning,
            chat_room_id=spec.chat_room_id,
            scenario_id=spec.scenario_id,
            aliases=merged_aliases,
        )
        self._by_id[merged.id] = merged
        for candidate in (merged.id, merged.model_name, merged.deployment_name, *merged.aliases):
            if candidate:
                self._by_key[_normalize_key(candidate)] = merged

    def resolve(self, requested: Any) -> ModelSpec | None:
        if not isinstance(requested, str) or not requested.strip():
            return None
        raw = requested.strip()
        if raw in self._by_id:
            return self._by_id[raw]
        return self._by_key.get(_normalize_key(raw))

    def list_ids(self) -> list[str]:
        return list(self._by_id.keys())

    def list_specs(self) -> list[ModelSpec]:
        return list(self._by_id.values())

    def update_from_datahub_rooms(
        self,
        documents: list[dict[str, Any]],
        *,
        preferred_room_id: int | None = DEFAULT_CHAT_ROOM_ID,
    ) -> int:
        updated = 0
        for room in documents or []:
            if not isinstance(room, dict):
                continue
            room_id = room.get("chatRoomsId")
            if preferred_room_id is not None and room_id != preferred_room_id:
                continue
            scenario_id = room.get("scenariosSid") or DEFAULT_SCENARIO_ID
            for item in room.get("llmModels") or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                resources = item.get("llmResources") or []
                first_res = resources[0] if resources and isinstance(resources[0], dict) else {}
                provider = str(first_res.get("providerName") or item.get("providerName") or "azure").strip()
                deploy_name = str(first_res.get("deployName") or name).strip()
                if not name or not deploy_name:
                    continue
                canonical_id = _canonical_id_for_name(name)
                supports_reasoning = bool(item.get("reasoning") or first_res.get("reasoning"))
                self.register(
                    ModelSpec(
                        id=canonical_id,
                        provider=provider,
                        model_name=name,
                        deployment_name=deploy_name,
                        model_id=item.get("id") if isinstance(item.get("id"), int) else None,
                        reasoning=supports_reasoning,
                        chat_room_id=int(room_id) if isinstance(room_id, int) else DEFAULT_CHAT_ROOM_ID,
                        scenario_id=str(scenario_id),
                    )
                )
                updated += 1
        return updated


def fetch_datahub_room_documents(token: str, *, timeout: int = 15) -> list[dict[str, Any]]:
    response = requests.get(
        DATAHUB_ROOMS_LIST_URL,
        params={"page": 1, "size": 500},
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    documents = data.get("documents") if isinstance(data, dict) else None
    return documents if isinstance(documents, list) else []
