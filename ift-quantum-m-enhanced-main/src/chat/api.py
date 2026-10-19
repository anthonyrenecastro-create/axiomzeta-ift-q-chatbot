from __future__ import annotations

import hmac
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from src.chat.providers import ProviderError, ProviderRouter
from src.chat.service import ChatService
from src.chat.storage import ChatStore
from src.quantum.context_optimizer import build_context_qubo, solve_exact, solve_greedy, solve_qaoa_aer


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    session_id: str | None = None
    provider: str = "ollama"
    persistent_memory: bool = True
    context_budget: int = Field(default=512, ge=16, le=4096)


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=20, ge=1, le=100)


class MemoryUpdateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=12000)


class QuantumExperimentRequest(BaseModel):
    utilities: list[float] = Field(min_length=1, max_length=8)
    redundancy: list[list[float]]
    choose: int = Field(ge=1, le=8)
    mode: str = "classical"
    shots: int = Field(default=256, ge=1, le=10000)
    seed: int = Field(default=7, ge=0, le=2147483647)

    @model_validator(mode="after")
    def validate_experiment(self):
        if self.choose > len(self.utilities):
            raise ValueError("choose cannot exceed the number of candidates")
        if len(self.redundancy) != len(self.utilities) or any(
            len(row) != len(self.utilities) for row in self.redundancy
        ):
            raise ValueError("redundancy matrix must be square and match utilities")
        if any(not math.isfinite(value) for value in self.utilities) or any(
            not math.isfinite(value) for row in self.redundancy for value in row
        ):
            raise ValueError("utilities and redundancy values must be finite")
        if self.mode not in {"classical", "quantum_simulation"}:
            raise ValueError("mode must be classical or quantum_simulation")
        return self


db_path = os.getenv("AXIOM_DB_PATH") or Path(__file__).resolve().parents[2] / "data" / "axiomzeta.sqlite3"
store = ChatStore(db_path)
provider_router = ProviderRouter()
service = ChatService(store, provider_router)
app = FastAPI(title="Axiom Zeta IFT-Q Intelligence", version="1.0.0")


def authenticated_user(authorization: Annotated[str | None, Header()] = None) -> str:
    token = os.getenv("AXIOM_API_TOKEN", "")
    if token:
        supplied = authorization.removeprefix("Bearer ") if authorization else ""
        if not hmac.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail={"code": "unauthorized", "message": "Valid bearer token required."})
    return os.getenv("AXIOM_USER_ID", "local")


UserId = Annotated[str, Depends(authenticated_user)]


@app.get("/api/v1/health")
def health() -> dict[str, object]:
    return {"status": "ok", "providers": provider_router.available()}


@app.get("/api/v1/providers")
def providers(_: UserId) -> dict[str, object]:
    return {"providers": provider_router.available(), "default": "ollama"}


@app.post("/api/v1/chat")
def chat(request: ChatRequest, user_id: UserId) -> StreamingResponse:
    if request.provider not in {"ollama", "gemini"}:
        raise HTTPException(status_code=422, detail={"code": "invalid_provider", "message": "Provider must be ollama or gemini."})
    if request.session_id and store.session(user_id, request.session_id) is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "Session not found."})

    def events() -> Iterator[str]:
        try:
            for fragment, metadata in service.stream(
                user_id=user_id,
                message=request.message,
                session_id=request.session_id,
                provider_name=request.provider,
                persistent_memory=request.persistent_memory,
                context_budget=request.context_budget,
            ):
                payload = {"type": "metadata", "data": metadata} if metadata is not None else {"type": "token", "text": fragment}
                yield f"data: {json.dumps(payload)}\n\n"
        except ValueError as error:
            yield f"data: {json.dumps({'type': 'error', 'code': 'invalid_session', 'message': str(error)})}\n\n"
        except ProviderError as error:
            yield f"data: {json.dumps({'type': 'error', 'code': 'provider_unavailable', 'message': str(error)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/v1/sessions")
def sessions(user_id: UserId) -> dict[str, object]:
    return {"sessions": store.list_sessions(user_id)}


@app.get("/api/v1/sessions/{session_id}")
def get_session(session_id: str, user_id: UserId) -> dict[str, object]:
    session = store.session(user_id, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "Session not found."})
    session["messages"] = store.messages(user_id, session_id)
    return session


@app.delete("/api/v1/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, user_id: UserId) -> Response:
    if not store.delete_session(user_id, session_id):
        raise HTTPException(status_code=404, detail={"code": "session_not_found", "message": "Session not found."})
    return Response(status_code=204)


@app.post("/api/v1/memory/search")
def search_memory(request: MemorySearchRequest, user_id: UserId) -> dict[str, object]:
    return {"items": store.search_memory(user_id, request.query, request.limit)}


@app.delete("/api/v1/memory/{memory_id}", status_code=204)
def delete_memory(memory_id: str, user_id: UserId) -> Response:
    if not store.delete_memory(user_id, memory_id):
        raise HTTPException(status_code=404, detail={"code": "memory_not_found", "message": "Memory item not found."})
    return Response(status_code=204)


@app.patch("/api/v1/memory/{memory_id}")
def update_memory(memory_id: str, request: MemoryUpdateRequest, user_id: UserId) -> dict[str, bool]:
    if not store.update_memory(user_id, memory_id, request.content):
        raise HTTPException(status_code=404, detail={"code": "memory_not_found", "message": "Memory item not found."})
    return {"updated": True}


@app.get("/api/v1/quantum/backends")
def quantum_backends(_: UserId) -> dict[str, object]:
    return {
        "backends": [
            {"id": "classical", "available": True, "execution": "classical", "default": True},
            {"id": "qiskit_aer", "available": _optional_module_available("qiskit_aer"), "execution": "quantum_simulation"},
            {"id": "aws_braket", "available": False, "execution": "quantum_hardware", "reason": "AWS Braket adapter is not implemented."},
        ]
    }


@app.get("/api/v1/benchmarks")
def benchmarks(_: UserId) -> dict[str, object]:
    return {"status": "not_implemented", "results": [], "message": "No chatbot benchmark results have been generated."}


@app.post("/api/v1/quantum/experiments")
def quantum_experiment(request: QuantumExperimentRequest, _: UserId) -> dict[str, object]:
    qubo = build_context_qubo(request.utilities, request.redundancy, request.choose)
    exact = solve_exact(qubo)
    greedy = solve_greedy(qubo)
    result: dict[str, object] = {
        "requested_mode": request.mode,
        "execution_mode": "classical",
        "exact": exact.__dict__,
        "greedy": greedy.__dict__,
        "quantum": None,
        "fallback": False,
    }
    if request.mode == "quantum_simulation":
        try:
            quantum = solve_qaoa_aer(qubo, shots=request.shots, seed=request.seed)
            result["quantum"] = quantum.__dict__
            result["execution_mode"] = quantum.execution_mode
        except Exception as error:
            result["fallback"] = True
            result["fallback_reason"] = f"{type(error).__name__}: {error}"
            result["quantum"] = {"solver": "not_run", "execution_mode": "classical_fallback"}
    return result


def _optional_module_available(module_name: str) -> bool:
    try:
        __import__(module_name)
        return True
    except ImportError:
        return False


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(Path(__file__).resolve().parents[2] / "index.html")