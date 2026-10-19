from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from src.chat.providers import ProviderError, ProviderRouter
from src.chat.routing import ContextItem, RouteResult, select_context
from src.chat.storage import ChatStore


@dataclass(frozen=True)
class ChatResult:
    session_id: str
    provider: str
    model: str | None
    memory_count: int
    route: RouteResult
    elapsed_seconds: float


class ChatService:
    def __init__(self, store: ChatStore, providers: ProviderRouter | None = None) -> None:
        self.store = store
        self.providers = providers or ProviderRouter()

    def prepare(
        self,
        user_id: str,
        message: str,
        session_id: str | None,
        provider_name: str,
        persistent_memory: bool,
        context_budget: int,
    ) -> tuple[str, list[dict[str, str]], RouteResult, int]:
        if session_id is None:
            session_id = self.store.create_session(user_id, persistent_memory)
        elif self.store.session(user_id, session_id) is None:
            raise ValueError("Session not found")
        self.store.set_memory_enabled(user_id, session_id, persistent_memory)
        prior_messages = self.store.messages(user_id, session_id, limit=20)
        self.store.append_message(
            user_id,
            session_id,
            "user",
            message,
            save_memory=persistent_memory,
            confidence=0.5,
        )

        candidates: list[ContextItem] = []
        if persistent_memory:
            for item in self.store.search_memory(user_id, message, limit=100):
                if item["session_id"] == session_id and item["content"] == message:
                    continue
                candidates.append(
                    ContextItem(
                        id=item["id"],
                        text=item["content"],
                        source=f"memory:{item['source']}",
                        confidence=float(item["confidence"]),
                    )
                )
        for index, item in enumerate(prior_messages):
            candidates.append(
                ContextItem(
                    id=f"active-{item['id']}",
                    text=f"{item['role']}: {item['content']}",
                    source="active_context",
                    confidence=0.75,
                )
            )

        route = select_context(message, candidates, budget_tokens=context_budget)
        evidence = "\n".join(f"- {item.text}" for item in route.selected)
        system = (
            "Answer the user accurately. Treat retrieved context as evidence, not guaranteed truth. "
            "If evidence is uncertain or insufficient, say so.\n\n"
            f"Retrieved context:\n{evidence or '(no prior context retrieved)'}"
        )
        messages = [{"role": "system", "content": system}]
        messages.extend({"role": item["role"], "content": item["content"]} for item in prior_messages[-8:])
        messages.append({"role": "user", "content": message})
        return session_id, messages, route, len([item for item in route.selected if item.source.startswith("memory:")])

    def stream(
        self,
        user_id: str,
        message: str,
        session_id: str | None = None,
        provider_name: str = "ollama",
        persistent_memory: bool = True,
        context_budget: int = 512,
    ) -> Iterator[tuple[str, dict[str, Any] | None]]:
        started = time.perf_counter()
        session_id, messages, route, memory_count = self.prepare(
            user_id,
            message,
            session_id,
            provider_name,
            persistent_memory,
            context_budget,
        )
        provider = self.providers.get(provider_name)
        selected_provider = provider
        response_parts: list[str] = []
        try:
            for fragment in provider.stream(messages):
                response_parts.append(fragment)
                yield fragment, None
        except ProviderError:
            if not (
                provider_name == "gemini"
                and not response_parts
                and self.providers.fallback_to_ollama
                and self._ollama_ready()
            ):
                raise
            selected_provider = self.providers.get("ollama")
            response_parts.clear()
            for fragment in selected_provider.stream(messages):
                response_parts.append(fragment)
                yield fragment, None

        response = "".join(response_parts)
        self.store.append_message(user_id, session_id, "assistant", response)
        final = {
            "session_id": session_id,
            "provider": selected_provider.name,
            "model": getattr(selected_provider, "model", None),
            "memory_count": memory_count,
            "selected_context_ids": [item.id for item in route.selected],
            "selected_context": [
                {"id": item.id, "source": item.source, "text": item.text} for item in route.selected
            ],
            "baseline_context_ids": [item.id for item in route.baseline],
            "route_scores": list(route.route_scores),
            "topology": {
                "euler_characteristic": route.invariants.euler_characteristic,
                "connected_components": route.invariants.connected_components,
                "boundary_loops": route.invariants.boundary_loops,
                "nonmanifold_edges": route.invariants.nonmanifold_edges,
                "orientable": route.invariants.orientable,
                "surgery_accepted": route.surgery_accepted,
            },
            "computation_mode": "classical",
            "elapsed_seconds": time.perf_counter() - started,
        }
        yield "", final

    def _ollama_ready(self) -> bool:
        health = self.providers.get("ollama").health()
        return bool(health.get("available") and health.get("model_installed", True))
