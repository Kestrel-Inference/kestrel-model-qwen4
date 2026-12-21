# kestrel-model-qwen4

模型协议和张量布局归本仓。加载预算由 engine/load_plan 汇总，驻留决策归 engine/placement，传输、缓存和失效归 qwen4/offload 与 kv_tier。保留显式零缓存和不支持分层时的错误。同步验证复用此库的 Qwen38。

草稿推理复用核心 kestrel-dflash2。engine/draft 只解析一次加载配置，预算和实际加载共用。Qwen4 负责采集层映射、候选验证、回滚和前缀快照。修改这条路径时，分别核对启用和禁用前缀缓存的生成结果。

仅对接 Kestrel v1.0 C ABI，版本和能力不符直接报错。禁止透传异常、panic 或语言运行时类型。通用策略放回核心。热路径不读环境变量，禁止 Python 和 libtorch。保护用户改动，权重、缓存和产物留在仓外。

Rust 文件最多 800 行，lint 抑制需附可审查理由。运行 `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test` 和 `cargo build`。设置 KESTREL_REF_PLUGIN_PATH 验证后端集成。
同级有 kestrel-core 时遵循其 AGENTS.md，从核心目录执行 `bash scripts/check.sh --all`。按实际运行报告测试、设备、跳过项和未验证能力。
