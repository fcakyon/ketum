<p align="center">
  <img src="docs/assets/ketum.svg" width="76" height="76" alt="ketum logo">
</p>

<h1 align="center">ketum</h1>

<p align="center">Mask IDs, account numbers and secrets on your own machine before text reaches an AI API.</p>

<p align="center">Turkish <code>ketum</code> (borrowed from Arabic <code>ketūm</code> and attested in Ottoman Turkish) means discreet or secret-keeping.</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.webp">
  <img src="docs/assets/hero-light.webp" width="860" alt="Animated demonstration showing ketum hiding two IBANs in a payment message locally into [ACCOUNT_1] and [ACCOUNT_2] with the repeated account sharing [ACCOUNT_1], sending only placeholders to Claude, ChatGPT or Gemini with zero real numbers seen, and restoring the original account numbers automatically on your device.">
</picture>

## Quickstart

Start the HTTP sidecar from a checkout with stable Rust. Rules-only mode needs no model weights.

```bash
cargo run --bin ketum-server -- --rules-only --host 127.0.0.1 --port 8092
```

Send it some text:

```bash
curl -s http://127.0.0.1:8092/redact \
  -H 'Content-Type: application/json' \
  -d '{"text": "Ask Alice about Sprint 6. api_key=sk-demo-1234567890abcdef"}'
```

The key is masked and the rest stays readable:

```json
{
  "text": "Ask Alice about Sprint 6. api_key=[SECRET_1]",
  "model": "ketum-rules-only",
  "revision": "v1",
  "redacted_spans": 1,
  "placeholder_counts": { "SECRET": 1 },
  "counters": { "SECRET": 1 },
  "protocol_version": 3
}
```

**Add the model.** Rules catch labeled and well-formed values. The GLiNER2 model also catches values such as `Passport U12345678`, as in the picture above. Point ketum at an exported bundle containing `onnx_manifest.json`, `tokenizer.json` and the ONNX files:

```bash
KETUM_MODEL_PATH=/models/pii KETUM_DTYPE=fp32 KETUM_THREADS=4 \
  cargo run --release --bin ketum-server -- --host 127.0.0.1
```

**Use Docker.** The runtime image contains no Python or PyTorch:

```bash
docker build -t ketum-server:local .
docker run --rm -p 127.0.0.1:8092:8092 -e KETUM_MODE=rules ketum-server:local
```

To use the model in Docker, replace `-e KETUM_MODE=rules` with `-v /models/pii:/models/pii:ro`.

## What gets masked, what stays

These synthetic examples all work in rules-only mode.

| Language | Input | Output |
| --- | --- | --- |
| English | `Card 4242 4242 4242 4242, cvv 123` | `Card [CARD_1], cvv [CARD_2]` |
| English | `Annual salary is $180,000. Ship on Tuesday.` | `Annual salary is [FINANCIAL_NOTE_1]. Ship on Tuesday.` |
| Turkish | `Ayşe Yılmaz, T.C. kimlik no 12345678901, saat 15:00` | `Ayşe Yılmaz, T.C. kimlik no [GOV_ID_1], saat 15:00` |
| Arabic | `ليلى حسن، رقم الحساب ١٢٣٤٥٦٧٨٩٠ يوم الثلاثاء` | `ليلى حسن، رقم الحساب [ACCOUNT_1] يوم الثلاثاء` |
| Spanish | `Lucía Pérez, número fiscal 12345678 el martes` | `Lucía Pérez, número fiscal [TAX_REF_1] el martes` |
| French | `Claire Martin, passeport 123456789, mardi à 15:00` | `Claire Martin, passeport [GOV_ID_1], mardi à 15:00` |
| Any | `Commit 9f8a2c4e1b7d, build 1234567, 10.0.0.1, 2026-11-20` | Unchanged |

Names, emails, places, dates and everyday numbers stay. To mask specific names too, pass them in `identities` and they become `[REDACTED_1]`. Repeated values reuse the same placeholder within one request (including across items in a batch), so the text still makes sense to a model. Pass `counters` to continue numbering into later requests.

## Integrate with AI agents and apps

### Claude Code, Codex and Antigravity

Start `ketum-server` once on `127.0.0.1:8092` with the ONNX model bundle so passport numbers and unlabeled values are covered too (`--rules-only` covers structured and labeled values only). Then pipe any sensitive file or clipboard text through [`examples/ketum-redact.mjs`](examples/ketum-redact.mjs):

```bash
cat support-ticket.txt | node examples/ketum-redact.mjs
node examples/ketum-redact.mjs --identity "Alice Morgan" --counters-file /tmp/ketum-counters.json note.txt
```

Add this rule to the instruction file your agent loads (`AGENTS.md` for Codex and Antigravity, or `CLAUDE.md` when present in Claude Code, checking `/memory` in Claude Code to confirm it loaded):

```markdown
Before reading customer logs, tickets or exports that may hold IDs, cards, IBANs or keys,
sanitize them locally with `node examples/ketum-redact.mjs <file>` against `http://127.0.0.1:8092` running the ONNX model.
Never read the raw file if redaction fails.
```

### Web apps and backends (Claude, OpenAI and Gemini)

Call `/redact` once in a shared helper before your outbound API call. Pass `includeMappings: true` when you want to restore placeholders in the model's reply locally with single-pass `restoreWithMappings` (leaving `mappings` off by default for Alim compatibility). In browsers, `ketum-wasm` can run the rules-only pass and `restore()` before text reaches your backend.

```js
import { redactWithKetum, restoreWithMappings } from "./examples/llm-providers.mjs"

const { text, mappings = {} } = await redactWithKetum(userPrompt, { includeMappings: true })

// Anthropic Claude
const reply = await anthropic.messages.create({ model: "claude-sonnet-4-5", max_tokens: 512, messages: [{ role: "user", content: text }] })

// OpenAI
await openai.responses.create({ model: "gpt-5-mini", input: text })

// Google Gemini
await ai.models.generateContent({ model: "gemini-2.5-flash", contents: text })

// Map placeholders back to their original values locally
const restored = restoreWithMappings(reply.content[0].text, mappings)
```

Run [`examples/llm-providers.mjs`](examples/llm-providers.mjs) directly (`node examples/llm-providers.mjs --dry-run`) to preview the full redact, AI API and local restore round-trip with repeated and multiple values of the same type without needing provider keys.

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
  <img src="docs/assets/benchmark-light.svg" width="1120" alt="ketum engine, Python ONNX FP32 and PyTorch BF16 compared. Runtime footprint 37, 165 and 1,100 MB. Peak RAM on the 32 KB text 2.03 GiB peak and 1.42 after, 2.09 peak and 1.47 after, and 2.92 peak and 1.24 after. Cold boot 1.40, 1.32 and 4.18 s. 32 KB stress latency 4.99, 4.91 and 4.12 s.">
</picture>

<details>
<summary>How we measured</summary>

- **Machine and model:** Ryzen 9 9900X with 2 inference threads, running `fastino/gliner2-privacy-filter-PII-multi` at revision `1cb4166094dc58fa8d836429f060d6c95f62b495`. All three runtimes were measured in the same 3-round interleaved session (rotating order each round).
- **Runtime footprint:** the 37 MB (35 MiB, 36,685,448 bytes) thin-LTO `ketum-server` binary with ONNX Runtime linked in, against each Python virtual environment. Each runtime's model artifacts are excluded. Rules-only mode runs with zero model weights.
- **Peak and resting RAM:** `VmHWM` peak and `VmRSS` after a 32 KB dotted table-of-contents stress request (`dots_32k`) with arena shrinkage and glibc `malloc_trim(0)` on all three runtimes (3-run medians: 2.03/1.42 GiB across 6 OS threads for `ketum engine`, 2.09/1.47 GiB across 27 OS threads for Python ONNX FP32, and 2.92/1.24 GiB across 5 OS threads for PyTorch BF16). `ketum engine` has the lowest peak ceiling, while PyTorch BF16 settles lowest after the request because its weights stay 16-bit.
- **Cold boot:** process start to the first healthy response for `ketum engine` (1.40 s median) and import plus model load for Python ONNX FP32 (1.32 s) and PyTorch BF16 (4.18 s).
- **Stress latency and CPU time:** 3-run medians on `dots_32k` (4.99 s wall / 9.25 s CPU for `ketum engine`, 4.91 s / 9.84 s for Python ONNX FP32, and 4.12 s / 8.03 s for PyTorch BF16). `ketum engine` uses a request-scoped tokenizer cache, ORT approximate GELU and flush-to-zero, length-sorted batching, bounded Tokio worker threads, and thin LTO. PyTorch BF16 runs faster on this CPU because Zen 5 accelerates BF16 with AVX-512 while ONNX Runtime's CPU EP executes FP32.
- **Why FP32:** dynamic INT8 was faster but missed sensitive values that FP32 caught in the synthetic fixtures, so exported bundles default to FP32.
- **Parity:** 0 of 13 multilingual live cases differed between `ketum engine` and the Python ONNX FP32 baseline.

</details>

## Workspace and targets

Everything builds from source today. Package releases are on the [roadmap](plan.md).

| Path | What it gives you |
| --- | --- |
| `crates/ketum-core` | Pure Rust rules, Unicode folding, chunking and placeholders for native and `wasm32-unknown-unknown` |
| `crates/ketum-ort` | Native GLiNER2 inference through ONNX Runtime |
| `crates/ketum-server` | HTTP v3 sidecar with `/health` and `/redact` |
| `crates/ketum-wasm` | Rules-only single and batch redaction for browsers and JS runtimes |
| `bindings/python` | PyO3 and `maturin` wheel scaffold with rules-only and ONNX redactors |
| `examples` | Zero-dependency Node CLI pipe for coding agents and Claude, OpenAI and Gemini helpers |
| `packages/npm` | Dual Node and browser WASM package built via `scripts/build-npm.mjs` |
| `crates/ketum-core/tests/fixtures/parity_cases.json` | Synthetic cases that keep the Rust rules aligned with the original Python filter |

<details>
<summary>Run the checks</summary>

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check -p ketum-wasm --target wasm32-unknown-unknown
```

</details>

<details>
<summary>HTTP v3 contract and Alim compatibility</summary>

`ketum-server` implements the same sidecar contract as Alim's Python privacy filter.

**`GET /health`** returns `200` and stays responsive while `/redact` is busy:

```json
{
  "ready": true,
  "protocol_version": 3,
  "profiles": ["default", "v2", "caption_v1"],
  "model": "ketum-rules-only",
  "revision": "v1"
}
```

**`POST /redact`** accepts a JSON object with a nonzero `Content-Length` up to 1 MiB (at most 131,072 total characters across `text` or `texts`, and 1 to 256 items when using `texts`):

| Field | Meaning |
| --- | --- |
| `text` or `texts` | One string or a list of strings. Send exactly one of the two. |
| `identities` | Optional list of names or phrases to mask |
| `counters` | Optional counters from an earlier response, so numbering continues |
| `profile` | Optional `default`, `v2` or `caption_v1`, returned in the response |
| `include_mappings` | Optional boolean (default `false`). When `true`, returns `mappings` mapping each placeholder to its first raw value for single-pass local restoration via `restore()`, omitted when `false` or when zero spans are redacted |

Responses use typed placeholders: `[ACCOUNT_1]`, `[CARD_1]`, `[GOV_ID_1]`, `[TAX_REF_1]`, `[SECRET_1]`, `[FINANCIAL_NOTE_1]` and `[REDACTED_1]`. A `texts` request returns `texts` instead of `text`.

| Status | Cause |
| --- | --- |
| `400` | Invalid input |
| `413` | Body over 1 MiB, empty, or missing `Content-Length` |
| `503` | Detector failure |

Errors never echo the input, and request bodies are never logged.

</details>

<details>
<summary>Environment variables and flags</summary>

Flags override valid environment settings, and `KETUM_*` names win over their `PII_*` equivalents. `auto` follows the bundle's `default_variant`, and legacy `bf16` or `bfloat16` overrides map to `fp32`.

| Variable | Flag | Default |
| --- | --- | --- |
| `KETUM_MODE` (`ort`, `rules`, `stub`) | `--rules-only`, `--stub` | `ort` |
| `KETUM_HOST` / `PII_HOST` | `--host` | `0.0.0.0` |
| `KETUM_PORT` / `PII_PORT` | `--port` | `8092` |
| `KETUM_MODEL_PATH` / `PII_MODEL_PATH` | `--model-path` | `/models/pii` |
| `KETUM_DTYPE` / `PII_DTYPE` (`auto`, `fp32`, `int8`) | `--dtype` | `auto` |
| `KETUM_THREADS` / `PII_THREADS` | `--threads` | `4` |

`--stub` adds the synthetic marker `ACCT998877` to the real rules for contract tests. `--healthcheck` probes a running server and exits.

</details>

## Releases and packages

Tagged `v*` releases run [`.github/workflows/release.yml`](.github/workflows/release.yml):

- **Prebuilt binaries:** `ketum-server-<tag>-<target>.tar.gz` and `SHA256SUMS.txt` on GitHub Releases for `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, and `aarch64-apple-darwin` (Linux binaries require glibc 2.38 or newer, such as Debian Trixie or Ubuntu 24.04, and macOS Apple Silicon binaries require macOS 13.4 or newer)
- **Container image:** multi-arch `ghcr.io/fcakyon/ketum-server:<tag>` built from the verified Linux binaries on `debian:trixie-slim` (minor and `latest` tags advance only on newer releases)
- **Crates, PyPI, and npm:** `ketum-core`, `ketum-ort`, and `ketum-server` on crates.io, `ketum` wheels on PyPI, and the `ketum` WASM package on npm via Trusted Publishing (first-time npm and crates.io bootstrap uses `NPM_TOKEN` and `CARGO_REGISTRY_TOKEN` once before OIDC Trusted Publishing can attach to the package)

## Roadmap

- **Browser:** pair `ketum-wasm` with `onnxruntime-web` for full model detection in the page.
- **Mobile:** ship an Expo and React Native SDK.
- **Images:** blur faces and mask IDs, cards and on-screen secrets.

<p align="center"><a href="plan.md">Roadmap</a> · <a href="AGENTS.md">Repository invariants</a> · <a href="LICENSE">MIT license</a></p>
