# Erratum F42 — `post_audit_eval_v2` Line-Ending Byte Integrity

- **Immutable preservation**: Files in `docs/audit_v101/post_audit_eval_v2/` (`corpus.jsonl`, `manifest.json`, `records.jsonl`, `summary.json`) are historical Phase 1–v1.0.1 audit artifacts and are preserved unmodified.
- **Root cause (F42)**: `docs/audit_v101/post_audit_eval_v2/corpus.jsonl` was originally hashed using LF (`\n`) bytes (`corpus_sha256: 35275ebf1b6d3cdad9a2b259cfee422f784628d5081e4b3c022a92f5aa521e9c`), while `.gitattributes` did not mark `docs/audit_v101/post_audit_eval_*/**` as `-text` during git checkout/archive extraction on Windows, causing CRLF normalization to alter on-disk SHA-256 while `models/router/v1/` and `datasets/` already carried `-text`.
- **Corrective action (RM-56)**:
  1. Added `docs/audit_v101/post_audit_eval_*/** -text` to `.gitattributes` so all versioned audit bundles retain exact bytes across Windows CRLF and LF checkouts.
  2. Added versioned `routemind_post_audit_v3` (`docs/audit_v101/post_audit_eval_v3/`) written in canonical binary LF bytes with non-`unknown` live Ollama digests and canonical payload SHA-256 verification.
  3. Kept `post_audit_eval_v2` immutable and published its `eval_v4` read-only regrade in `docs/audit_v101/post_audit_eval_v2/regraded_eval_v4_summary.json`.
