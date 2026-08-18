# Security Policy

Do not report API keys, personal information or sensitive campus records in a public issue.

The application treats emergency, safety, medical, privacy, financial and approval-related
queries as restricted intents. Model output must never override a stricter rule-based decision.

Before a public deployment:

- replace demo data with reviewed, traceable sources;
- configure authentication, rate limiting and HTTPS at the reverse proxy;
- store model credentials in a secret manager;
- review logs to ensure raw queries and secrets are not persisted.
