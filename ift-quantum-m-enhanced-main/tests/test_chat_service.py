from __future__ import annotations

from collections.abc import Iterator

from src.chat.providers import ProviderRouter
from src.chat.service import ChatService
from src.chat.storage import ChatStore


class FakeProvider:
    name = "fake"
    model = "test-model"

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        assert any(message["role"] == "system" for message in messages)
        yield "A"
        yield " reply."

    def health(self) -> dict[str, object]:
        return {"available": True, "provider": self.name}


def test_store_scopes_sessions_and_memory_by_user(tmp_path) -> None:
    store = ChatStore(tmp_path / "memory.sqlite3")
    session_id = store.create_session("alice")
    message_id = store.append_message("alice", session_id, "user", "Remember topology", save_memory=True)
    memory = store.search_memory("alice", "topology")

    assert len(memory) == 1
    assert memory[0]["content"] == "Remember topology"
    assert store.search_memory("bob", "topology") == []
    assert store.session("bob", session_id) is None
    assert store.update_memory("alice", memory[0]["id"], "Corrected topology note")
    assert store.search_memory("alice", "Corrected")[0]["content"] == "Corrected topology note"
    assert store.delete_memory("alice", memory[0]["id"])
    assert store.search_memory("alice", "topology") == []
    assert store.messages("alice", session_id)[0]["id"] == message_id


def test_chat_service_streams_and_persists_response(tmp_path) -> None:
    store = ChatStore(tmp_path / "chat.sqlite3")
    provider = FakeProvider()
    router = ProviderRouter(ollama=provider)
    service = ChatService(store, router)

    events = list(service.stream("local", "What did I ask?", provider_name="ollama"))
    session_id = events[-1][1]["session_id"]
    assert "".join(fragment for fragment, metadata in events if metadata is None) == "A reply."
    assert events[-1][1]["provider"] == "fake"
    assert [item["role"] for item in store.messages("local", session_id)] == ["user", "assistant"]


def test_memory_opt_out_keeps_active_turns_but_saves_no_long_term_memory(tmp_path) -> None:
    store = ChatStore(tmp_path / "optout.sqlite3")
    session_id = store.create_session("local", memory_enabled=False)
    store.append_message("local", session_id, "user", "Do not remember this", save_memory=False)

    assert store.messages("local", session_id)
    assert store.search_memory("local", "remember") == []