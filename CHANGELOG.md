# Changelog

All notable changes to this project are documented here.

## [1.2.0] - 2026-08-17

### Added

- Grid-searched fixed RRF defaults plus feature-flagged adaptive retrieval ablation.
- A 400-case deterministic stress suite for colloquial, noisy and typo queries.
- Traced read-only Agent workflows with explicit confirmation for write previews.
- Prometheus metrics with a compatibility JSON diagnostics endpoint.
- Reproducible concurrent API load testing and CI performance smoke checks.

### Improved

- Added an mtime-aware knowledge-row cache, improving the measured local tool/risk
  workload from 93.93 to 503.65 requests per second.

## [1.1.0] - 2026-08-17

### Added

- BM25 and BGE hybrid retrieval with reciprocal-rank fusion.
- Content-addressed embedding cache.
- Offline retrieval ablation and risk evaluation.
- Read-only knowledge metadata tools.
- Readiness and metrics endpoints.
- Docker, GitHub Actions and MIT license.
- Server-owned retrieval and policy-environment controls.
- DeepSeek-compatible defaults without provider-specific request fields.

## [1.0.0] - 2026-08-12

- Initial standalone campus knowledge QA release.
