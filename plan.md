# ketum Roadmap

Local-first cross-platform anonymizer for text, documents, code, and images.

## Phase 1: Initial Rust Workspace (Current Branch)

- `crates/ketum-core`: Pure Rust library with zero OS, network, filesystem, or ONNX Runtime dependencies. Compiles cleanly on native targets and `wasm32-unknown-unknown`. Ports Alim's `services/pii/redact.py` deterministic rules, Unicode folding, separator collapsing, precision guards, bounded GLiNER2 chunking, `EntityDetector` trait, and value-consistent typed placeholder assignment.
- `crates/ketum-ort`: Native ONNX Runtime backend powered by `ort`, `tokenizers`, and `ndarray`. Loads `onnx_manifest.json` bundles for modular or fused GLiNER2 flat entity extraction over the 11-label set, with synthetic mock backend unit tests that run without downloaded model weights.
- `crates/ketum-server`: Lightweight `axum` and `tokio` HTTP server matching Alim's v3 sidecar contract (`/health` and `/redact`), supporting single and batch redaction, profiles `default`, `v2`, and `caption_v1`, 1 MiB body limit, serialized single-worker inference, concurrent `/health`, fail-closed `503` responses with zero echoed input, and zero request body logging. Includes `--rules-only` and `--stub` modes for deterministic contract testing.
- `crates/ketum-wasm`: Thin `wasm-bindgen` wrapper exposing `redact_rules_only` and `redact_batch_rules_only` over `ketum-core`. Verified with `cargo check -p ketum-wasm --target wasm32-unknown-unknown`.
- `bindings/python`: Standalone PyO3 and `maturin` wheel scaffold excluded from default workspace members so `cargo test --workspace` succeeds without Python development headers.
- `crates/ketum-core/tests/fixtures/parity_cases.json`: Golden synthetic parity fixture ported from Alim's `services/pii/test_redact.py`, verified in `ketum-core` integration tests alongside 32 KB chunking stress tests.
- `Dockerfile`: Multi-stage Rust build producing a minimal non-root (`65532:65532`) runtime image exposing port `8092` with zero Python or PyTorch in the runtime stage.

## Phase 2: Package Distribution and Alim Migration

- Publish `ketum-core` and `ketum-ort` to `crates.io`.
- Publish PyPI wheels built via `maturin` with bundled or optional `ort` execution providers.
- Publish npm packages covering Node N-API native bindings and browser WASM builds.
- Publish multi-arch GHCR container images for `ketum-server`.
- Switch Alim `services/pii/deploy.sh` to run `ketum-server` with an exported GLiNER2 ONNX bundle while preserving the HTTP v3 sidecar contract.

## Phase 3: Browser and Mobile SDKs

- Browser SDK combining `ketum-wasm` rules and chunking with `onnxruntime-web` using WebGPU and WASM SIMD fallback.
- Mobile Expo and React Native SDK generated via `uniffi-bindgen-react-native` JSI Turbo Modules with an Expo Config Plugin, targeting CoreML on iOS and NNAPI or XNNPACK on Android.
- Compact distilled text ONNX models under 80 MB alongside an instant rules-only mode under 1 MB.

## Phase 4: Multimodal Document and Image PII

- Local face detection and blurring using lightweight ONNX detectors such as SCRFD or YuNet.
- Visual ID, card, and screen-secret redaction via local OCR with mask or blur bounding boxes.
- Format-aware sanitizers for PDF, email, and source code designed as a drop-in local proxy or SDK before third-party AI API calls.

## Phase 5: Offline Training and Export Pipeline

- Separate PyTorch training, finetuning, evaluation, and ONNX export and quantization pipeline under `training/`.
- Keep PyTorch and Hugging Face training dependencies completely outside runtime Rust crates, wheels, SDKs, and container images.
