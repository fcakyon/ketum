# ketum

Local-first cross-platform anonymizer for text, documents, code, and images.

The name `ketum` comes from Ottoman, Turkish, and Arabic meaning discreet or secret-keeping.

## Architecture

| Path | Role |
| --- | --- |
| `crates/ketum-core` | Pure Rust rules, Unicode folding, precision filters, GLiNER2 chunking, `EntityDetector` trait, and placeholder pipeline. Compiles on native and `wasm32-unknown-unknown`. |
| `crates/ketum-ort` | Native ONNX Runtime GLiNER2 backend using `ort`, `tokenizers`, and `ndarray`, driven by `onnx_manifest.json`. |
| `crates/ketum-server` | Lightweight `axum` and `tokio` HTTP v3 sidecar compatible with Alim's `/health` and `/redact` contract. |
| `crates/ketum-wasm` | Thin `wasm-bindgen` wrapper exposing rules-only single and batch redaction for browser and JS runtimes. |
| `bindings/python` | Standalone PyO3 and `maturin` wheel scaffold (excluded from default workspace members). |
| `fixtures/parity_cases.json` | Golden synthetic parity vectors ported from Alim's `services/pii/test_redact.py`. |

## Quickstart

Ensure Rust is on your `PATH`:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
```

Run formatting, lints, tests, and the WASM check:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p ketum-wasm --target wasm32-unknown-unknown
```

Run the HTTP v3 sidecar in rules-only mode (no model weights required):

```bash
cargo run --bin ketum-server -- --rules-only --host 127.0.0.1 --port 8092
```

Run in contract-stub mode (flags synthetic marker `ACCT998877` in addition to real rules):

```bash
cargo run --bin ketum-server -- --stub --host 127.0.0.1 --port 8092
```

Run with an exported GLiNER2 ONNX model directory containing `onnx_manifest.json` and `tokenizer.json`:

```bash
KETUM_MODEL_PATH=/models/pii KETUM_THREADS=4 cargo run --release --bin ketum-server
```

Build the slim multi-stage container image (zero Python or PyTorch in runtime):

```bash
docker build -t ketum-server:local .
docker run --rm -p 8092:8092 -e KETUM_MODE=rules ketum-server:local
```

## Alim HTTP v3 Compatibility

- `GET /health` returns HTTP `200`:
  `{"ready": true, "protocol_version": 3, "profiles": ["default", "v2", "caption_v1"], "model": "...", "revision": "..."}`
- `POST /redact` accepts JSON objects with `1 MiB` max body size:
  - Single mode: `{"text": "...", "identities": [...], "counters": {...}, "profile": "default"}`
  - Batch mode: `{"texts": ["..."], "identities": [...], "counters": {...}, "profile": "caption_v1"}`
- Responses return typed local placeholders (`[ACCOUNT_1]`, `[CARD_1]`, `[GOV_ID_1]`, `[TAX_REF_1]`, `[SECRET_1]`, `[FINANCIAL_NOTE_1]`, `[REDACTED_1]`), `protocol_version: 3`, `model`, `revision`, `redacted_spans`, `placeholder_counts`, and updated `counters`.
- Errors return `400` on invalid input, `413` on oversized or missing-length payloads, and `503` on detector failures with zero echoed input.
- Environment compatibility variables: `KETUM_MODE`, `KETUM_HOST` / `PII_HOST`, `KETUM_PORT` / `PII_PORT`, `KETUM_MODEL_PATH` / `PII_MODEL_PATH`, `KETUM_THREADS` / `PII_THREADS`.

See [plan.md](plan.md) for the phased roadmap and [AGENTS.md](AGENTS.md) for repository invariants.
