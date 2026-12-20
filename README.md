# kestrel-model-qwen4

Qwen4 / Qwen3.8-Exp model package for **Kestrel Inference Runtime** (Model Package ABI v1.0).

Qwen4/Qwen3.8-Exp weights, GDN/QSA/MoE/PLE/vision, DFlash2 drafter, tiered KV/expert offload, chunked prefill, protocol/tokenizer/tool parser.

## Build & test

```bash
cargo build --release
KESTREL_REF_PLUGIN_PATH=/path/to/kestrel_backend_cpu_or_nvidia_plugin cargo test
```

The cdylib is `target/release/kestrel_model_qwen4.{dll,so,dylib}` with
`model.json` (`name=kestrel-model-qwen4`, `packageVersion=1.0.0`, `abiMajor=1`, `abiMinor=0`).
Dependencies are pinned to `kestrel-core` tag `v1.0.0`.
