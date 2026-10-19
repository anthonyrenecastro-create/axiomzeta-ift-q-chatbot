from __future__ import annotations

from collections.abc import Iterator

from fastapi.testclient import TestClient

from src.chat import api
from src.chat.providers import ProviderRouter
from src.chat.service import ChatService
from src.chat.storage import ChatStore


class FakeProvider:
    name = "fake"
    model = "offline-test"

    def stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        yield "Local "
        yield "test response"

    def health(self) -> dict[str, object]:
        return {"available": True, "provider": self.name}


def configure_api(monkeypatch, tmp_path) -> TestClient:
    store = ChatStore(tmp_path / "api.sqlite3")
    monkeypatch.setattr(api, "store", store)
    monkeypatch.setattr(api, "service", ChatService(store, ProviderRouter(ollama=FakeProvider())))
    monkeypatch.delenv("AXIOM_API_TOKEN", raising=False)
    monkeypatch.setenv("AXIOM_USER_ID", "test-user")
    return TestClient(api.app)


def test_api_streams_chat_and_lists_saved_session(monkeypatch, tmp_path) -> None:
    client = configure_api(monkeypatch, tmp_path)
    response = client.post("/api/v1/chat", json={"message": "Explain edge flips"})

    assert response.status_code == 200
    assert '"text": "Local "' in response.text
    assert '"type": "metadata"' in response.text
    session_id = response.text.split('"session_id": "')[1].split('"')[0]
    assert client.get(f"/api/v1/sessions/{session_id}").json()["messages"][-1]["content"] == "Local test response"


def test_configured_api_token_protects_user_routes(monkeypatch, tmp_path) -> None:
    client = configure_api(monkeypatch, tmp_path)
    monkeypatch.setenv("AXIOM_API_TOKEN", "test-secret")

    assert client.get("/api/v1/sessions").status_code == 401
    assert client.get("/api/v1/sessions", headers={"Authorization": "Bearer test-secret"}).status_code == 200


def test_quantum_experiment_endpoint_runs_simulator_and_validates_mode(monkeypatch, tmp_path) -> None:
    import pytest

    pytest.importorskip("qiskit_aer")
    client = configure_api(monkeypatch, tmp_path)
    response = client.post(
        "/api/v1/quantum/experiments",
        json={
            "utilities": [0.9, 0.8, 0.3],
            "redundancy": [[0, 0.7, 0], [0.7, 0, 0], [0, 0, 0]],
            "choose": 2,
            "mode": "quantum_simulation",
            "shots": 64,
            "seed": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["execution_mode"] == "quantum_simulation"
    assert response.json()["quantum"]["metadata"]["simulator"] == "Qiskit Aer statevector simulator"
    invalid = client.post(
        "/api/v1/quantum/experiments",
        json={"utilities": [1], "redundancy": [[0]], "choose": 1, "mode": "aws_braket"},
    )
    assert invalid.status_code == 422