# Deployment Checklist

This service is packaged as a single ASGI container. A production deployment should
place it behind an HTTPS reverse proxy or managed ingress.

## Required runtime state

- Mount a persistent volume at `/app/.hf_cache` for the BGE model.
- Mount a persistent volume at `/app/.index_cache` for document embeddings.
- Provide model credentials through the deployment platform's secret manager.
- Set `QA_ENVIRONMENT=production` when the knowledge policy has been reviewed for production.
- Keep `QA_HYBRID_ADAPTIVE=false` unless a representative evaluation supports enabling it.
- Replace the in-memory LangGraph checkpointer with a persistent SQLite or PostgreSQL
  implementation before running multiple workers or requiring restart-safe approvals.
- Apply a retention policy to abandoned human-review threads.

## Health and telemetry

- Liveness: `GET /health`
- Readiness: `GET /ready`
- Prometheus scrape target: `GET /metrics`
- Local JSON diagnostics: `GET /metrics.json`
- Executable graph diagnostics: `GET /api/ai/campus-qa/graph`

The ingress should apply authentication, request-size limits, rate limiting and access
logs. Do not log request bodies because user questions may contain personal information.

## Release verification

```bash
python -m ruff check src tests eval scripts
node --check web/app.js
python -m pytest --cov=campus_ai_algorithm.campus_qa --cov-fail-under=70
python scripts/validate_knowledge_base.py
docker compose config --quiet
docker compose up --build
python scripts/load_test.py --requests 200 --concurrency 20
```

Before exposing a public demo, disable external LLM calls or set a strict provider budget,
and use only the bundled synthetic data.

For the human-review flow, verify both `approve` and `reject` requests against
`POST /api/ai/campus-qa/resume`. The demo returns `executed=false` in both cases; do not
connect a real write-side integration without authentication, idempotency and audit logs.
