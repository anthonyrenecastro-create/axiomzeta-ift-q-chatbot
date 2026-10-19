# Deployment

## Linux and macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
uvicorn src.chat.api:app --host 127.0.0.1 --port 8000 --env-file .env
```

Install Ollama separately, pull a model, and set `OLLAMA_MODEL` and `OLLAMA_BASE_URL`. Gemini requires `pip install -e '.[gemini]'`, `GOOGLE_API_KEY`, and `GEMINI_MODEL` in the backend environment only.

## Windows PowerShell

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
Copy-Item .env.example .env
uvicorn src.chat.api:app --host 127.0.0.1 --port 8000 --env-file .env
```

## Docker Compose

Copy `.env.example` to `.env`, set `OLLAMA_MODEL` to a model tag, then run `docker compose up --build`. Pull the model inside the Ollama service with `docker compose exec ollama ollama pull <model>`. Persistent app data and model data use separate named volumes.

The API serves the UI and `/docs` from the same process. This local setup has no TLS, user registration, distributed rate limiter, PostgreSQL, background worker, or cloud quantum integration. For any network-exposed deployment, set a strong `AXIOM_API_TOKEN`, terminate TLS at a trusted proxy, restrict network access, and secure the persistent volume. A long-running backend is required for any future Braket tasks; short-lived frontend/serverless functions are not a suitable task worker.

## Optional cloud configuration

Gemini keys remain server-side. `.env.example` documents `AWS_PROFILE=axiom-zeta` and `AWS_REGION=us-east-1` as future adapter defaults; this build does not submit AWS Braket tasks. Classiq remains an optional existing experiment dependency (`pip install -e '.[quantum]'`).