# kestrel-model-qwen4

Qwen4 / Qwen3.8-Exp model package for **Kestrel Inference Runtime** (Model Package ABI v1.0).

Qwen4/Qwen3.8-Exp weights, GDN/QSA/MoE/PLE/vision, DFlash2 drafter, tiered KV/expert offload, chunked prefill, protocol/tokenizer/tool parser.

## Loading and speculative decoding

Rust callers pass one `Qwen4LoadConfig` to `Qwen4Model::load`. The engine
resolves the draft sidecar once. Explicit quantization takes precedence over
the environment. The same `DraftPlan` drives residency estimates and loading.
Budget for draft weights, working buffers and per-slot ring KV separately.

Qwen4 captures each target tap one layer after the configured layer ID.
`kestrel-dflash2` projects the taps and proposes tokens. Qwen4 verifies them
and rolls back rejected rows. With prefix caching enabled, verification stops
at the next block boundary so a snapshot contains only committed rows.

## Placement

The loader reserves recurrent and draft state plus the requested free VRAM.
It keeps the requested KV blocks resident when possible and fits the routed
expert cache into the remaining device budget. W4, W8 and supported NVFP4
experts can use host storage. If even a zero-slot pool is too large, QSA can
stage selected KV rows from host pages. The loader preserves the requested
context and reports failure when the minimum resident set cannot fit.

For explicit file-backed placement, append these options to `generate` or
`serve` with a dedicated writable directory for each engine. The values are
examples in MiB. Zero expert cache slots exercise CPU expert execution.

```bash
--model-option denseQuant=w8 --model-option expertQuant=w4 \
--model-option expertVramMb=0 --model-option expertStoreDir="$CACHE/experts" \
--model-option kvTierRamMb=64 --model-option kvStoreDir="$CACHE/kv"
```

KV tiering requires a context longer than the model's QSA selection width.
Explicit tier configuration selects which tiers to enable. The expert budget
is a ceiling, rounded down to complete slots. The KV budget limits the page
cache. Without storage directories the backing data lives in host memory.
Dense weights, the draft and workspaces still require device capacity.

## Memory placement

Set `tierRamMb` and `tierSsdMb` to bound combined expert and KV backing.
With `tierStoreDir`, the loader can spill to its experts and kv subdirectories
when memory is insufficient. Use one directory per live instance.
When both tiers are active and device capacity limits the expert pool,
expert slots can borrow unused KV staging bytes between forward passes.
Changing the slot count synchronizes the stream and invalidates cached experts.

## Build & test

```bash
cargo build --release
KESTREL_REF_PLUGIN_PATH=/path/to/kestrel_backend_cpu_or_nvidia_plugin cargo test
```

The cdylib is `target/release/kestrel_model_qwen4.{dll,so,dylib}` with
`model.json` (`name=kestrel-model-qwen4`, `packageVersion=1.0.0`, `abiMajor=1`, `abiMinor=0`).
Dependencies are pinned to `kestrel-core` tag `v1.0.0`.
