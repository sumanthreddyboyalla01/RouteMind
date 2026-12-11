# Security Policy

## Scope & Operational Threat Model

RouteMind (`v1.0.1`) is a local-first AI inference routing workbench and experimental research platform.

- **Supported Deployment Posture**: Single trusted local operator binding strictly to loopback `127.0.0.1` (`workers=1`) with local Ollama (`127.0.0.1:11434`), plus the standalone read-only static portfolio demonstration (`frontend/dist-demo/`).
- **Explicitly Out of Scope / Unsupported**:
  - Public or multi-tenant hosting of the FastAPI inference backend or Ollama daemon.
  - Treating LLM source delimiters (`<UNTRUSTED_SOURCE_DATA>`) as a formal OS security sandbox.
  - Open-world factual truth certification, full JSON Schema Draft 2020-12 compliance, or formally interruptible arbitrary PCRE evaluation (`_validate_safe_regex` uses a bounded Python stdlib `re` syntax subset).
  - Semantic response caching enabled by default (`semantic_cache_enabled=False`) or automated regexes serving as complete PII detection without explicit `allow_source_cache` opt-in.

## Supported Versions

| Version | Status |
|---|---|
| `1.0.1` | Supported (latest audited release) |
| `<= 1.0.0` | Unsupported (superseded by `v1.0.1` security & verification fixes) |

## Reporting a Vulnerability

If you discover a security, privacy, or verification bypass vulnerability in RouteMind:

1. **Do not** disclose active exploits, sensitive telemetry samples, or unredacted credentials in public GitHub issues or pull requests.
2. Report privately via **GitHub Security Advisories** (`Security` tab -> `Report a vulnerability`) on [sumanthreddyboyalla01/RouteMind](https://github.com/sumanthreddyboyalla01/RouteMind/security/advisories/new).
3. Include minimal reproduction inputs (synthetic/redacted only), affected module paths, commit hash, and expected vs. observed behavior.
