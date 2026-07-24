# Submission Checklist

以下清单用于正式实验完成后的人工复核。`[ ]` 不代表当前已经完成；当前
manifest 仍为 `not_run`，不得把 CPU smoke 的随机模型输出当作实验结果。

## Data provenance

- [ ] 数据来源、许可证和本地预处理已记录。
- [ ] train/val/test manifest hash 和类别列表可复现。
- [ ] 仓库不含数据集图片或私有路径。

## Fixed baseline

- [ ] FixedVQVAE 使用独立训练和固定 256 Token 报告。
- [ ] fixed checkpoint、评估 JSON/CSV 和重建图在外部实验存储中可追溯。

## Adaptive model

- [ ] CA-CFRVQ 配置使用 `gate.initial_rate=0.5`。
- [ ] dynamic 分支从 shared pretrain 初始化并记录 gate 重置元数据。
- [ ] release 配置使用 deterministic K-means-only fine 初始化，并明确关闭 recycling。
- [ ] `full_start_initialized.pt` 记录 fine-centre hash，且未在 resume 时重复初始化。

## Budget

- [ ] coarse → full → dynamic 阶段状态和 ramp 已保存。
- [ ] dynamic `best_budget.pt` 满足最终预算约束，或明确标记 fallback。
- [ ] soft/hard rate、Token 分位数和塌缩指标已审查。

## Codec

- [ ] 每图只保存 coarse ID、packed mask 和稀疏 fine ID。
- [ ] 理论 payload、mask side bits、core bits 和容器字节数均已报告。

## Independent decoding

- [ ] encode → save → load → decode round-trip 已复现。
- [ ] decoder 测试证明不调用 encoder、gate 或原图。

## Evaluation

- [ ] threshold 仅在 validation split 校准。
- [ ] test 读取已固定 threshold，不使用测试误差选门限。
- [ ] per-image CSV、metrics JSON 和重建图完整且样本 ID 一致。

## Content-awareness evidence

- [ ] 复杂度仅用于分析，未加入训练损失。
- [ ] complexity 与 Token/质量相关性、分位数和塌缩诊断均已导出。

## Figures

- [ ] 图使用一致误差图标度、明确 Token/core bits/PSNR/SSIM 标题。
- [ ] 自动选择的简单/复杂案例和规则已保存。

## Report

- [ ] `report/report.pdf` 为 4～8 页，并且图表来自可复现结果文件。
- [ ] 不包含 smoke 指标、未运行实验的数值或未声明的 LPIPS/码率结果。

## Reproducibility

- [ ] `audit/environment.json`、`audit/preflight.json` 和原始日志已在提交外安全归档。
- [ ] `python scripts/preflight_audit.py` 全部核心命令返回 0。
- [ ] `python scripts/check_submission.py --root . --strict` 无阻断项。
- [ ] 正式 checkpoint 满足 `docs/checkpoint_contract.md` 的 schema 和 config/model hash 校验。
- [ ] `experiments/registry.yaml` 中只有实际验证过 required outputs 的条目可标为 `completed`。

## Packaging

- [ ] GitHub Actions Python 3.10/3.11 CPU pytest 已通过。
- [ ] 仓库不含 `__pycache__`、`.pytest_cache`、虚拟环境、checkpoint 或数据集图片。

## Known limitations

- [ ] 说明未运行的实验、预算 fallback、硬率偏差和已知模型限制。
- [ ] 不将 absence of results 表述为模型性能结论。
