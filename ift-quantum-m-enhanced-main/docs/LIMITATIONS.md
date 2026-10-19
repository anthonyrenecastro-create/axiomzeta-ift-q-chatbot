# Limitations

- Ollama chat requires a separately installed/running server, a configured model, and compatible local resources. No bundled LLM runs offline by itself.
- Gemini adapter support is optional and credential-dependent. Token usage is not currently surfaced, and fallback is opt-in.
- Default context vectors are deterministic token hashing, not a learned embedding. Ollama embedding requests exist but are not integrated into memory indexing.
- SQLite lexical search is not PostgreSQL/vector retrieval. There are no summary consolidation jobs, retention policy scheduler, or sensitive-content classifier.
- API bearer authentication uses one configured shared token and one configured user identity. It is not a multi-user identity provider; rate limiting and CSRF policy are not implemented.
- The semantic 2D mesh construction and route weights are experimental choices. No paired quality benchmark yet establishes benefit over the relevance-only baseline.
- QAOA runs only on local Qiskit Aer simulation for up to eight candidates. It is not called by normal chat. No measured hardware results or quantum speedup are claimed.
- AWS Braket, hardware cost guards/task cancellation, and Classiq-powered chat/optimization are not implemented.
- The frontend exposes chat/session selection and route telemetry. Memory correction/deletion APIs, configurable computation mode controls, experiment dashboard, and benchmark results viewer are not yet surfaced in the UI.
- The full A/B/C/D LLM benchmark suite, CI workflow, PostgreSQL backend, and production-grade deployment setup remain outstanding.