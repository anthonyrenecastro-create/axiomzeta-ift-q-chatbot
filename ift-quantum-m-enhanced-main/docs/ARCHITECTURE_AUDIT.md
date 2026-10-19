# Architecture Audit

**Audit date:** 2026-10-19

## Repository baseline

- Python package: `ift-quantum-manifold-prototype` (Python >=3.10), with NumPy, SciPy, Matplotlib, and optional Classiq support.
- Existing tests: 19 tests pass with the declared dependencies installed (`pytest -q`). The initial environment lacked NumPy; installing `.[dev]` resolved collection without source changes.
- The repository is a research prototype. It contains a static `index.html`, experiment CLI, run serialization, paired benchmark code, and a notebook, but no conversational API, session layer, database-backed memory, or model-provider router.

## Operational research components

- `src/experiments/adaptive_manifold.py` runs adaptive and fixed-topology experiments on the original simplicial mesh.
- `src/manifold/mesh.py` builds a 2D rectangular triangulation and derives edges and adjacency from triangular faces.
- `src/manifold/invariants.py` computes mesh invariants. `src/topology/surgery.py` proposes edge flips and accepts only topology-preserving candidates with an improved objective.
- `src/dynamics/` and `src/providers/classical_lorenz.py` provide classical Lorenz-network evolution. `src/providers/recorded_data.py` replays recorded states.
- `src/experiments/` contains experiment configuration, execution, serialization, and paired benchmark paths. Existing scientific behavior and artifacts should remain unchanged.

## Experimental and incomplete quantum components

- `src/quantum/simulator_provider.py` implements a classical Lorenz Euler step; it is not a quantum-circuit simulator.
- `src/quantum/hardware_provider.py` raises `NotImplementedError`; AWS Braket is not integrated.
- `src/quantum/classiq_provider.py` optionally synthesizes a small arithmetic circuit when Classiq is installed. It does not execute a complete manifold feedback loop.
- `src/providers/classiq_provider.py` is an optional state-provider scaffold; `evolve` is explicitly unimplemented.
- No QUBO/context-selection experiment or quantum task router is present. No quantum advantage is established or claimed by the existing README.

## Planned integration points

1. Add an isolated chatbot package with typed language-model interfaces, a default local Ollama adapter, and optional Gemini configuration. Keep API secrets server-side and dependencies optional where practical.
2. Add SQLite-backed, user/session-scoped memory with provenance and a persistent-memory opt-out. Memory retrieval should precede response synthesis.
3. Add semantic context selection as a separate adapter. It may consume the existing mesh/topology API but must not replace the adaptive-manifold implementation or claim that a generic graph is the IFT engine.
4. Add a bounded context-selection optimization experiment with classical baselines first. A simulator or cloud backend must be optional, explicitly selected, and independently labeled from hardware execution.
5. Add an API and runnable local experience without making Ollama, Gemini, AWS, or Classiq mandatory for tests.

## Current limitations and risks

- The project currently cannot satisfy conversational requirements without new backend and UI components.
- There are no existing auth, rate-limit, user-isolation, secret-management, or deployment layers to extend; these must be designed rather than assumed.
- Existing mesh triangulations model 2D geometry, not semantic meaning. Any semantic mapping needs documented coordinate construction and must demonstrate that topology-aware routing changes selected context, with a vector/graph-ranking baseline on identical inputs.
- External LLMs, embeddings, Gemini, Braket, and Classiq require optional dependencies and/or credentials; default tests must remain offline and deterministic.
- The original tests establish a regression baseline, but do not validate any future conversational, memory, API, or circuit behavior.
