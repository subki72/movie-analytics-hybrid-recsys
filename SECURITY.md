# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 1.0.x   | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in this repository:

1. **Do NOT open a public GitHub issue** for undisclosed vulnerabilities.
2. Submit a private report via GitHub Security Advisories (`Security -> Advisories -> Report a vulnerability`).
3. Include affected file paths, reproduction steps, and estimated severity.
4. Initial acknowledgement will be provided within **48 hours**.

## Security Controls

- **Secret Hygiene**: `.env`, `.env.*` (except `.env.example`), `*.pem`, `*.key`, and private credentials are excluded in `.gitignore`.
- **Safe Model Execution**: The production FastAPI service fits pure `scikit-learn` TF-IDF and `TruncatedSVD` matrices from validated tabular inputs rather than deserializing large untrusted `.pkl` binaries in HTTP workers.
- **API Hardening**: Pydantic v2 strict input validation, configurable sliding-window rate limiting (`429 Retry-After`), restricted `CORSMiddleware`, and a global exception boundary returning generic HTTP `500` payloads without stack traces.
- **Automated Scanning**: Weekly Dependabot updates (`semver-major` ignored), Semgrep SAST, and Trivy container vulnerability scanning in CI.
- **Container Hardening**: Multi-stage `python:3.11-slim` Docker image running as non-root `appuser`.
