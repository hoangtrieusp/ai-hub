# Security Policy

## Supported Versions

`ai-hub` follows a rolling release model on the `main` branch. Only the latest commit on `main` receives security fixes.

| Version / Branch | Supported |
| ---------------- | --------- |
| `main` (latest)  | Yes       |
| Older commits / forks | No   |

## Reporting a Vulnerability

**Do not report security vulnerabilities through public GitHub Issues or Pull Requests.**

Please report vulnerabilities privately using **GitHub Security Advisories**:
- [Report a vulnerability](https://github.com/hoangtrieusp/ai-hub/security/advisories/new)

### Response Timeline
- **Acknowledgment**: Within 72 hours.
- **Triage & Assessment**: Within 7 days.
- **Fix & Coordinated Disclosure**: Prioritized based on severity.

## Zero-Secrets Policy

1. **Never commit credentials or local env files**: `.env`, `.env.*`, `.dev.vars`, `.dev.vars.*`, `kaggle.json`, private keys (`*.pem`, `*.key`), or tokens (`AI_HUB_ADMIN_TOKEN`, `AI_HUB_WORKER_TOKEN`, `ALERT_WEBHOOK_SECRET`, `HF_TOKEN`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`).
2. **No hardcoded personal infrastructure**: Do not hardcode live Cloudflare Worker URLs, Apps Script deployment URLs, or personal Kaggle slugs outside `.env.example` placeholders.
3. **CI/Workflow safety**: Never echo, log, or exfiltrate `${{ secrets.* }}` in `.github/workflows/`.
4. **Incident response**: If a secret is accidentally committed, revoke and rotate it immediately, then notify `@hoangtrieusp` via a private advisory.
