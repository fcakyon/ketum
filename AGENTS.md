# ketum Repository Contract

## Architecture Invariants

- **`ketum-core` purity**: Keep `crates/ketum-core` pure Rust with zero OS, network, filesystem, `ort`, or `getrandom` dependencies. It must compile cleanly on `wasm32-unknown-unknown`. Use `BTreeMap` for serialized maps so output order is deterministic.
- **No Python or PyTorch in runtime**: Never add Python, PyTorch, or Transformers dependencies to `crates/*` or the `Dockerfile` runtime stage. Offline training and ONNX export belong exclusively in Phase 5 under `training/`.
- **Char-offset parity**: All rule spans, model spans, chunk bounds, and collapsed-separator jump maps inside `ketum-core` use Unicode scalar value (`char`) indices to match Python `str` indexing identically. Convert byte offsets through `CharIndex`.
- **Workspace isolation**: Keep `bindings/python` excluded from default workspace members so `cargo test --workspace` works without Python headers.

## Alim HTTP v3 Sidecar Compatibility

- `GET /health` returns HTTP `200` with `ready: true`, `protocol_version: 3`, `profiles: ["default", "v2", "caption_v1"]`, non-empty `model`, and non-empty `revision`. It must remain responsive while `/redact` is busy.
- `POST /redact` accepts exactly one of `text` (single) or `texts` (batch), optional `identities`, optional `counters`, and optional `profile` (`default`, `v2`, `caption_v1`). Omit `profile` from responses when absent or empty in the request.
- Enforce a 1 MiB body limit (`413`), reject malformed or out-of-range inputs (`400`), and fail closed on detector errors or panics (`503`) with zero echoed input.
- Serialize inference on a single dedicated worker thread. Never log request bodies, raw text, or extracted spans.

## Parity and Verification

- Keep `crates/ketum-core/tests/fixtures/parity_cases.json` aligned with deterministic rules, precision guards, batch isolation, counter continuation, and chunking rules.
- Run these checks before finishing any change:
  - `export PATH="$HOME/.cargo/bin:$PATH"`
  - `cargo fmt --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`
  - `cargo check -p ketum-wasm --target wasm32-unknown-unknown`

## Style Rules

- Zero semicolons in text, comments, docstrings, and Markdown (standard Rust syntax is fine).
- Zero em-dashes anywhere.
- Zero banned words (`consolidate`, `modernize`, `streamline`, `flexible`, `delve`, `establish`, `enhanced`, `comprehensive`, `optimize`).
- Zero private data, secrets, or raw logs.
