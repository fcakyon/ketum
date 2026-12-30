# ketum

Python bindings for `ketum`, a local-first engine that masks IDs, account numbers, cards, and secrets before text leaves your device.

## Install

```bash
pip install ketum
```

Linux wheels require glibc 2.39 or newer (for example Ubuntu 24.04 or Debian Trixie), and macOS Apple Silicon wheels require macOS 13.4 or newer.

## Rules-only quickstart

Deterministic rules run with zero model weights and support opt-in local restoration:

```python
import ketum

text = "IBAN DE89 3704 0044 0532 0130 00 and api_key=sk-demo-1234567890abcdef"
result = ketum.redact_rules_only(text, include_mappings=True)

print(result["text"])
# IBAN [ACCOUNT_1] and api_key=[SECRET_1]

restored = ketum.restore(result["text"], result.get("mappings", {}))
assert restored == text
```

`"mappings"` is omitted when `include_mappings` is `False` or when zero spans are redacted.

## Local ONNX Runtime

Load an exported GLiNER2 ONNX bundle (`onnx_manifest.json`, `tokenizer.json`, and the ONNX files) for passport numbers and unlabeled values:

```python
import ketum

redactor = ketum.Redactor.from_onnx("/models/pii", threads=4)

single = redactor.redact("Passport U12345678", include_mappings=True)
batch = redactor.redact_batch(
    ["IBAN DE89 3704 0044 0532 0130 00", "Repeat DE89370400440532013000"],
    include_mappings=True,
)
```

Use `ketum.Redactor.from_rules_only()` to construct the same object interface without model weights.

## Links

See the [ketum repository](https://github.com/fcakyon/ketum) for exported ONNX bundle details, benchmarks, the HTTP sidecar, WASM bindings, and license information.
