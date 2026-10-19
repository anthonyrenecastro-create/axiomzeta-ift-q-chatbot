# Architecture

## Implemented request path

1. The browser posts a validated message to `POST /api/v1/chat` and consumes Server-Sent Events.
2. FastAPI resolves the local user identity or checks a configured bearer token.
3. `ChatService` checks/creates the user-owned SQLite session, adds the active user turn, and optionally retrieves persistent memory.
4. `src.chat.routing` encodes context with deterministic hashed token vectors, projects vectors to 2D, builds a Delaunay triangulation, and evaluates existing topology invariants and optional edge surgery.
5. Mesh shortest-path closeness contributes to context scores. The same candidates are ranked with relevance alone as a baseline. Selected evidence is included in the provider system message.
6. The selected provider streams text. Gemini fallback to Ollama is opt-in and only occurs before a usable stream has been emitted.
7. The assistant turn and route/provider metadata are persisted/emitted.

## Module boundaries

- `src/chat/providers.py`: provider protocol, Ollama HTTP adapter, optional Gemini SDK adapter, provider registry.
- `src/chat/storage.py`: SQLite sessions, active messages, memory provenance and user-scoped operations.
- `src/chat/routing.py`: deterministic semantic adapter and mesh-aware evidence selection.
- `src/chat/service.py`: chat orchestration, memory and provider handoff.
- `src/chat/api.py`: FastAPI validation, authorization, SSE and versioned routes.
- `src/quantum/context_optimizer.py`: bounded QUBO model, classical baselines, optional local QAOA simulation.
- Existing `src/manifold`, `src/topology`, and `src/experiments` remain the original research implementation.

## Boundaries and guarantees

The semantic adapter is not a replacement for a trained embedding model. Hashed token vectors are a reproducible local baseline; the Ollama embedding endpoint is exposed by the provider but is not yet wired into persistent vector search. The projected 2D mesh is a routing experiment and does not establish that language has an intrinsic simplicial topology. Edge surgery uses the existing engine and documented squared-edge-length objective, and accepted operations must preserve the engine's topology invariants.

SQLite is the supported store. The default identity is a single local user; bearer-token authentication can protect a deployment, but this build does not provide registration, multi-tenant identity, or PostgreSQL. See [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md) and [LIMITATIONS.md](LIMITATIONS.md).