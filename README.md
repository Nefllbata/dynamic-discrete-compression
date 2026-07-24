# Dynamic Discrete Compression

## Frozen experiment default

The release default for every adaptive/shared experiment is deterministic
**K-means-only** fine-codebook initialization: Kf=512, D=128, 32,768 residual
samples from at most 512 train images, 10 chunked K-means iterations, seed 42.
Fine dead-code recycling remains an explicit, tested experimental feature but
is disabled by default. Tiny-ImageNet is an engineering pilot only; formal
results must use mini-ImageNet or an ImageNet subset.

Training may use AMP. Official threshold calibration, dynamic encoding, and
reported evaluation use canonical FP32 inference and TokenPacket decode. Fast
batched inference is exploratory only. Checkpoints, datasets, outputs, audit
artifacts, and token files are external experiment artifacts and must not be
committed.

```bash
python scripts/validate_run_contract.py \
  --config configs/pilot_tinyimagenet/shared.yaml --mode train
```

See [experiment pipeline](docs/experiment_pipeline.md) and
[checkpoint contract](docs/checkpoint_contract.md) before running the shared,
static, dynamic, fixed, or target-dataset stages.

## Official dynamic inference

Training may use AMP, but official dynamic threshold calibration, encoding, and
reported quality use canonical FP32 inference.  Canonical mode disables AMP and
TF32 and runs the complete adaptive encode route one image at a time, so an
outer DataLoader batch size cannot change a TokenPacket on the same software,
hardware, and checkpoint.  It is slower than fast batched inference; measure
and report that overhead rather than treating it as free.  Decoder-only display
may still batch packets.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8  # required for CUDA canonical inference
python evaluate.py --config configs/pilot/dynamic_cfrvq_r050.yaml \
  --checkpoint CHECKPOINT --split val --calibrate-threshold \
  --inference-profile canonical --output-dir OUTPUT/val
python evaluate.py --config configs/pilot/dynamic_cfrvq_r050.yaml \
  --checkpoint CHECKPOINT --split test --threshold-file OUTPUT/val/threshold_calibration.json \
  --inference-profile canonical --official --output-dir OUTPUT/test
```

`fast` is exploratory only and must write to a directory labelled `fast` or
`noncanonical`.  Official metrics are calculated from TokenPacket decode, not
from a direct forward reconstruction.  Canonical reproducibility is not a
claim of bitwise equality across different PyTorch versions, GPU models, or
CPU/GPU execution.  See [canonical inference](docs/canonical_inference.md).

本仓库提供本地 ImageFolder 数据加载、固定 VQ-VAE、CA-CFRVQ 训练与预算控制，以及 CA-CFRVQ 的真实离散 Token 编码/独立解码。它不会下载数据；当前没有 GAN、Transformer、预训练感知网络或实验结果。

## 项目结构

```text
dynamic-discrete-compression/
├── README.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── base.yaml
│   ├── fixed_vq.yaml
│   └── dynamic_cfrvq_r*.yaml
├── compression/
│   ├── format.py
│   └── bitrate.py
├── datasets/
│   ├── __init__.py
│   ├── image_folder.py
│   ├── split_manifest.py
│   └── transforms.py
├── utils/
│   ├── __init__.py
│   ├── config.py
│   └── seed.py
├── models/                 # FixedVQVAE 与 AdaptiveCFRVQ
├── quantizers/             # EMA 码本
├── losses/, metrics/, training/
├── train.py, evaluate.py
├── encode.py, decode.py
├── tests/
│   └── test_*.py
└── docs/superpowers/
    ├── plans/2026-07-18-data-foundation-plan.md
    └── specs/2026-07-18-data-foundation-design.md
```

## 安装

需要 Python 3.10 或更高版本。建议在项目根目录创建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 准备本地数据

数据根目录采用 ImageFolder 风格：每个一级子目录代表一个类别，类别目录内可以继续嵌套图片。例如：

```text
/path/to/my-images/
├── cat/
│   ├── 001.jpg
│   └── indoor/002.png
└── dog/
    ├── 001.jpeg
    └── outdoor/002.webp
```

程序只扫描本地目录，不会自动下载任何数据。支持的扩展名为 `.jpg`、`.jpeg`、`.png`、`.ppm`、`.bmp`、`.pgm`、`.tif`、`.tiff` 和 `.webp`，匹配时不区分大小写。

只应加载可信的本地目录和 manifest。指向文件的符号链接以及手写 JSONL 中的绝对 `path` 可能引用数据根目录之外的文件；代码不会把数据根目录当作安全边界，加载器会打开 manifest 实际指向的路径。

## 配置

`configs/base.yaml` 的完整默认配置如下：

```yaml
project:
  output_dir: outputs

data:
  root: data/images
  manifest_dir: data/manifests
  image_size: 128
  num_classes: 100
  max_train_per_class: 200
  max_val_per_class: 25
  max_test_per_class: 25
  batch_size: 32
  num_workers: 4
  seed: 42

train:
  seed: 42
  amp: true

model:
  name: placeholder
```

其中 `data.seed` 控制 manifest 划分，`train.seed` 控制采样和数据加载；二者都必须是 `0` 到 `2**64 - 1`（含）的整数。`project.output_dir`、`train.amp` 与 `model.name` 都会由后续模型、训练和评估入口使用；`base.yaml` 的 `model.name: placeholder` 仅是数据基础配置的占位值。

`--config`、`data.root` 和 `data.manifest_dir` 中的相对路径都相对于启动命令时的当前工作目录解析，而不是相对于 YAML 文件目录。建议从项目根目录运行命令，并为项目外的数据和 manifest 使用绝对路径。

可以直接编辑 YAML，例如把 `data.root`、`data.manifest_dir`、`data.num_classes` 和每类划分上限改成自己的数据设置。也可以在 manifest 命令末尾使用任意数量的 `key=value` 覆盖；值按 YAML 类型解析：

```bash
python -m datasets.split_manifest --config configs/base.yaml data.root=/path/to/my-images data.manifest_dir=/path/to/manifests data.num_classes=2 data.max_train_per_class=100 data.max_val_per_class=10 data.max_test_per_class=10
```

路径含空格时，要用 shell 引号包住整个 `key=value`，例如 `'data.root=/path/to/my images'`。覆盖值会按 YAML 解析；若字符串含 YAML 特殊语法或可能被识别成其他类型，应再给值加 YAML 引号并由外层 shell 引号保护，例如 `'data.root="/path/to/[images]: set"'`。

## 生成 manifest

使用基础配置时，精确命令为：

```bash
python -m datasets.split_manifest --config configs/base.yaml
```

命令在 `data.manifest_dir` 下生成四个文件：

- `train.jsonl`
- `val.jsonl`
- `test.jsonl`
- `classes.txt`

重复运行会先暂存新内容，再以带回滚的事务性发布方式替换 `data.manifest_dir` 下已有的这四个同名条目。重要的同名文件应另存，或为 manifest 使用专用目录。发布失败且回滚成功时会恢复旧文件；若回滚本身不完整，则抛出 `RuntimeError`，并在错误中给出保留的 `.manifest-recovery-*` 恢复目录。

每条 JSONL 记录恰好包含 `path`、`class_name`、`class_index` 和 `split` 四个字段，例如：

```json
{"path":"/path/to/my-images/cat/001.jpg","class_name":"cat","class_index":0,"split":"train"}
```

`path` 是解析后的绝对路径。一级类别目录按名称字典序排列，`classes.txt` 每行记录一个类别，行号从 0 起即为稳定的 `class_index`。每类图片经确定性乱序后，严格按 train → val → test 顺序和各自 cap 无放回截取，因此同一配置与文件集合会得到相同 manifest，三个 split 不重叠。

当实际类别数与 `data.num_classes` 不一致，或某类图片少于三个划分上限之和时，程序会记录 warning 并使用现有图片继续生成。由于先满足 train，图片很少时 val 或 test 可能为空；三个 cap 都允许配置为 0，但 `build_dataloaders` 要求 train manifest 至少包含一条记录，因此训练用途应设置 `max_train_per_class > 0` 并确保本地树中有受支持的图片。manifest 保存绝对路径；如果移动或重命名原始数据，必须重新运行生成命令。

## 加载数据

先生成 manifest，再加载配置并构造三个 DataLoader：

```python
from datasets import build_dataloaders
from utils.config import load_config

config = load_config(
    "configs/base.yaml",
    [
        "data.manifest_dir=/path/to/manifests",
        "data.batch_size=8",
        "data.num_workers=0",
    ],
)
loaders = build_dataloaders(config)
batch = next(iter(loaders["train"]))
```

`loaders` 的键固定为 `train`、`val`、`test`。每个 batch 是以下字典：

| 键 | 内容 |
| --- | --- |
| `image` | 浮点张量 `[B, 3, image_size, image_size]`，值域 `[0, 1]` |
| `label` | 整数类别索引张量 `[B]` |
| `path` | 长度为 `B` 的绝对路径列表 |
| `id` | 长度为 `B` 的稳定 SHA-256 路径标识列表 |

训练集启用 shuffle，验证集和测试集保持顺序。train、val、test 的生成器 seed 分别为 `(train.seed + 0/1/2) mod 2**64`；当 `num_workers=0` 时，每次新建迭代器的主进程增强 seed 也按 `2**64` 递增取模。PyTorch 为 worker 设置种子，`seed_worker` 再从 `torch.initial_seed()` 派生 Python 随机种子。`pin_memory` 仅在 CUDA 可用时启用。

### 图像变换

训练变换的精确顺序为：

1. `RandomResizedCrop(image_size, scale=(0.8, 1.0))`
2. `RandomHorizontalFlip()`
3. `ToTensor()`

验证和测试变换的精确顺序为：

1. `Resize(round(image_size * 9 / 8))`
2. `CenterCrop(image_size)`
3. `ToTensor()`

默认 `image_size=128`，因此验证和测试首先 `Resize(144)`。所有 split 都不使用 `Normalize`，张量保持在 `[0, 1]`。

## 常见错误

- 缺少任一 `train.jsonl`、`val.jsonl` 或 `test.jsonl` 时会抛出 `FileNotFoundError`，并提示运行 `python -m datasets.split_manifest --config configs/base.yaml`。
- manifest 生成阶段按扩展名扫描，不预先解码图片；加载损坏或不可解码的图片时会抛出包含原始路径的 `RuntimeError`。
- 同一 manifest 内的重复规范化路径、split 字段与文件名不符，以及 split 内或跨 split 对同一底层文件的重复引用都会被拒绝；这包括解析到同一路径的符号链接和设备号/inode 相同的硬链接，检查同时覆盖 manifest 生成和 `build_dataloaders` 加载手写 manifest。

## 验证

```bash
python -m compileall -q datasets utils tests
python -m pytest tests/test_config.py tests/test_dataset.py -q
```

## CA-CFRVQ 离散 Token 编码

Token 编码仅适用于 `model.name: adaptive_cfrvq` 的兼容 checkpoint。它对输入图片应用与验证集相同的 `Resize(144) → CenterCrop(128) → ToTensor()` 预处理，输出每图一个无 pickle 的 `.npz` 文件和 `encode_summary.csv`：

```bash
python encode.py \
  --config configs/dynamic_cfrvq_r050.yaml \
  --checkpoint outputs/dynamic_cfrvq_r050/checkpoints/best_budget.pt \
  --input /path/to/image-or-directory \
  --output outputs/dynamic_cfrvq_r050/tokens \
  --threshold 0.5
```

每个 `TokenPacket` 使用 version 1，且只含如下字段：

| 字段 | dtype / shape | 含义 |
| --- | --- | --- |
| `version` | `uint16` scalar | 当前为 `1` |
| `original_hw` | `uint16[2]` | 固定为 `[128,128]` |
| `coarse_hw` | `uint8[2]` | `[8,8]` |
| `fine_scale` | `uint8` scalar | `2` |
| `kc`, `kf` | `uint16` scalar | 粗/细码本大小 |
| `coarse_indices` | `uint16[8,8]` | 64 个粗码本 ID |
| `fine_mask_packed` | `uint8[8]` | 64 个行优先粗区域 mask，经 `np.packbits(..., bitorder="big")` 打包 |
| `fine_indices` | `uint16[4*M]` | 仅 M 个激活区域的残差 ID |
| `model_hash` | 固定宽度 Unicode scalar | decoder 侧模型参数 SHA-256 |

激活区域按 8×8 粗网格行优先遍历；每个区域的四个细 ID 顺序为 `(0,0)`、`(0,1)`、`(1,0)`、`(1,1)`。文件绝不保存 dense 16×16 细索引、encoder feature、量化 embedding 或原图。

解码仅从 `.npz`、兼容 checkpoint 和配置恢复图片，不读取原图，也不会执行 encoder、coarse head 或 gate：

```bash
python decode.py \
  --config configs/dynamic_cfrvq_r050.yaml \
  --checkpoint outputs/dynamic_cfrvq_r050/checkpoints/best_budget.pt \
  --tokens outputs/dynamic_cfrvq_r050/tokens \
  --output outputs/dynamic_cfrvq_r050/decoded
```

解码默认严格检查 `model_hash`。只有在明确的兼容性排查中才可加 `--allow-model-hash-mismatch`；该选项会记录醒目的 warning，输出像素不再保证与编码模型相对应。`decode_summary.csv` 与 `encode_summary.csv` 同时报告理论 Token 成本和实际容器字节数。

理论成本不会把 NPZ 文件大小当作熵编码结果：`core_bits = 64*ceil(log2(kc)) + len(fine_indices)*ceil(log2(kf)) + 64`，最后 64 位是 mask 成本。对于 `Kc=Kf=512`，全粗包为 640 bits（0.0390625 bpp），全细包为 2944 bits（0.1796875 bpp）；NPZ 额外包含 ZIP/字段元数据开销。

## 统一评估、阈值校准与公平比较

`evaluate.py` 统一支持 `fixed_vq`、adaptive `coarse`、`full`、`dynamic`、`static`，以及带 `--tokens` 的 `decode_from_saved_tokens`。所有路径都会切换到 `eval()`、使用 `no_grad`，并在结束时验证 EMA buffer 未变化。

动态门限只能在验证集上校准；测试集必须显式给出 `--threshold` 或读取验证阶段产生的阈值文件：

```bash
python evaluate.py \
  --config configs/dynamic_cfrvq_r050.yaml \
  --checkpoint CKPT \
  --split val \
  --calibrate-threshold \
  --output-dir outputs/dyn_r050/val

python evaluate.py \
  --config configs/dynamic_cfrvq_r050.yaml \
  --checkpoint CKPT \
  --split test \
  --threshold-file outputs/dyn_r050/val/threshold_calibration.json \
  --output-dir outputs/dyn_r050/test
```

`configs/static_cfrvq_192.yaml` 使用固定棋盘格（32 个粗区域、192 payload Token）；`configs/static_cfrvq_200.yaml` 使用同一确定性优先序的 34 个区域（200 payload Token）。静态 mask 对所有图片相同，因此 side bits 为 0；动态 mode 始终将逐图 8×8 mask 计为 64 side bits，即使某张图全开或全关。

评估目录包含 `metrics.json`、扩展的 `per_image.csv` 与少量原图/重建图。CSV 同时写入质量、Token 数、payload bit、mask side bit、总 core bit、bpp、门控统计和两个码本 perplexity；`metrics.json` 还保存 split manifest hash 与 checkpoint model hash。使用已有 token 评估时，token 文件名必须和 manifest 的稳定 image ID 一一对应，且解码不会调用 encoder 或 gate。

比较器拒绝空结果或不同 sample-ID 集合，并输出明确区分 payload Token、side bits、总 core bits、质量均值/逐图配对差异以及网络架构的 `comparison.csv`：

```bash
python evaluate.py \
  --compare outputs/static192/test outputs/dyn_r050/test \
  --output-dir outputs/comparisons/r050
```

比较标签包括固定 256 Token 对动态、payload-token-matched（例如 static 192 对 dynamic 平均 192）和 total-bit-matched（例如 static 200 对 dynamic 192 + 64 mask bits）。这些是逻辑 bit 的公平视图，不代表熵编码后的文件大小。

LPIPS 仅是可选额外指标。若需尝试本地环境支持，可安装 `pip install lpips`；评估不会自动联网下载任何 LPIPS 或 backbone 权重。依赖/本地权重不可用时，`per_image.csv` 中的 `lpips` 留空，`metrics.json` 记录明确原因，核心 MSE/PSNR/SSIM 评估仍会完成。

## 离线 Token 分析与报告图

`metrics/complexity.py` 仅用于评估后的分析，绝不会传入模型、门控或训练损失。对 RGB 图像先转为 Rec. 709 亮度 `Y`，随后计算：

```text
edge_energy = mean(sqrt(Sobel_x(Y)^2 + Sobel_y(Y)^2))
high_frequency_energy = mean((Y - GaussianBlur(Y))^2)
complexity = 0.6 * norm_P5_P95(edge_energy)
           + 0.4 * norm_P5_P95(high_frequency_energy)
```

归一化使用当前验证或测试集合的 P5/P95，截断到 `[0,1]`；常数指标以 0 贡献，避免 NaN。分析从既有 CSV 与 manifest（推荐）生成新的派生文件，不会覆盖原始 `per_image.csv`：

```bash
python analyze_tokens.py \
  --per-image-csv outputs/dyn/test/per_image.csv \
  --manifest manifests/test.jsonl \
  --output-dir outputs/dyn/test/analysis
```

也可以在 CSV 路径为相对路径时改用 `--image-root /path/to/images`。输出目录包含：

- `per_image_with_complexity.csv`：原行加原始/归一化复杂度及复杂度四分位；
- `analysis_summary.json`：Token 分布、Spearman 相关、四分位质量统计；
- `collapse_diagnostics.json`：当 `std_tokens < 4` 或众数 Token 占比大于 `0.8` 时标记 `possible_collapse`；
- `token_histogram.png`、`token_boxplot_by_complexity_quartile.png`、`complexity_token_scatter.png`、`gate_probability_histogram.png`、`quality_vs_tokens.png`。

复杂度与 Token 的正相关不是成功条件；弱、负或不可定义的相关会写入机器可读的诊断提示。静态结果没有门控概率时，概率直方图会明确标注不可用，而不会绘制虚构的零线。

报告图从分析 CSV 和已保存结果生成，默认案例永远由复杂度最低/最高四分位内的最低 Token、最高 Token 和中位 Token 样本自动选择。若额外给出静态结果目录，也加入动态相对静态 PSNR 改善最大和最小的案例。所有选择规则和 id 都保存在 `selected_cases.json`；`--ids` 仅追加作者指定案例，不会替代默认案例。

```bash
python visualize.py \
  --results-dir outputs/dyn/test \
  --analysis-csv outputs/dyn/test/analysis/per_image_with_complexity.csv \
  --output-dir outputs/dyn/test/figures \
  --fixed-results-dir outputs/fixed/test \
  --static-results-dir outputs/static192/test \
  --coarse-results-dir outputs/dyn/coarse_test \
  --full-results-dir outputs/dyn/full_test \
  --tokens-dir outputs/dyn/test/tokens \
  --ids IMAGE_ID_1 IMAGE_ID_2
```

该命令可生成原图/固定/动态重建、平均 RGB 绝对误差、粗网格 mask 叠加、coarse/dynamic/full 三档、训练曲线、平均空间细化频率以及简单/复杂案例网格的报告版与调试版图像。mask 叠加与空间频率只从保存的 `TokenPacket` 解包；没有 `--tokens-dir` 时会在图中和日志中明确标注不可用，绝不会重新运行 encoder 或 gate。误差图在一次运行中使用统一的 `[0, max]` 色标。所有绘图使用 matplotlib Agg 后端、180 DPI，适合无显示器环境。

## 可复现实验矩阵与脚本

本仓库把实验意图集中写在 [experiments/manifest.yaml](experiments/manifest.yaml)。所有条目初始均为 `not_run`，不包含质量或码率结果。每份训练配置都是完整 YAML（没有隐式继承），都有 `experiment.name`，默认输出目录为 `outputs/<experiment.name>`；训练器会把实际加载并覆盖后的完整配置写入该目录的 `resolved_config.yaml`。

| 实验 | 配置 | 初始化 | 关键差异 | 逻辑 side bits |
| --- | --- | --- | --- | ---: |
| 固定基线 | `fixed_vq.yaml` | 固定随机种子 | 256 固定 Token，独立训练 | 0 |
| 共享预训练 | `shared_adaptive_pretrain.yaml` | 固定随机种子 | Phase A coarse 8 epoch → Phase B full 12 epoch | 64 |
| 动态分支 | `dynamic_cfrvq_r025/r050/r075.yaml` | `shared_pretrain.pt` 仅权重/EMA 初始化 | Phase C 20 epoch，目标 `rho=0.25/0.50/0.75`，ramp 5 epoch | 64 |
| 静态 192 | `static_cfrvq_192.yaml` | 同一共享预训练 | 32 个固定细化组，192 payload Token | 0 |
| 静态 200 | `static_cfrvq_200.yaml` | 同一共享预训练 | 34 个固定细化组，200 payload Token | 0 |
| 预算消融 | `ablations/lambda_budget_{2,10,50}.yaml` | 同一共享预训练 | 仅 `lambda_budget_final` 为 2、10、50；固定 `rho=0.50` | 64 |

`shared_pretrain.pt` 是共享训练的 `last.pt` 副本。动态、静态和消融分支使用 `--init-checkpoint`：它严格加载兼容的模型与 EMA 权重，但故意从新的 optimizer、scheduler、global step 和 phase 开始；`RESUME=1` 则只恢复各自的 `last.pt`，不会回到 coarse 阶段。

所有 shell 入口都使用 `set -euo pipefail`，不删除目录，也不会在非空输出目录上静默覆盖。支持以下环境变量：`DATA_ROOT`、`MANIFEST_DIR`、`OUTPUT_ROOT`、`DEVICE`、`PYTHON`、`DRY_RUN=1` 和 `RESUME=1`。默认设备是 `cpu`，不设置 `CUDA_VISIBLE_DEVICES`。开始长训练前可先检查命令而不产生文件：

```bash
DRY_RUN=1 DATA_ROOT=/path/to/images MANIFEST_DIR=/path/to/manifests \
  OUTPUT_ROOT=/path/to/outputs bash scripts/train_dynamic.sh
```

正式顺序如下；脚本会在启动训练、评估或绘图前打印解析后的关键配置。

```bash
# 1. 覆盖数据与输出路径后，独立训练 fixed 基线
DATA_ROOT=/path/to/images MANIFEST_DIR=/path/to/manifests \
  OUTPUT_ROOT=/path/to/outputs DEVICE=cuda bash scripts/train_fixed.sh

# 2. 一次共享 Phase A/B，随后分支训练 dynamic r025/r050/r075 与 static 192/200
DATA_ROOT=/path/to/images MANIFEST_DIR=/path/to/manifests \
  OUTPUT_ROOT=/path/to/outputs DEVICE=cuda bash scripts/train_dynamic.sh

# 3. 从同一共享 checkpoint 做 5 epoch 的 lambda=2/10/50 短程 Phase C 消融
DATA_ROOT=/path/to/images MANIFEST_DIR=/path/to/manifests \
  OUTPUT_ROOT=/path/to/outputs SWEEP_EPOCHS=5 DEVICE=cuda bash scripts/run_budget_sweep.sh

# 4. 验证集校准动态阈值，再在测试集评估；随后作配对比较
DATA_ROOT=/path/to/images MANIFEST_DIR=/path/to/manifests \
  OUTPUT_ROOT=/path/to/outputs DEVICE=cuda bash scripts/evaluate_all.sh

# 5. 从已有评估 CSV 生成分析与报告图
DATA_ROOT=/path/to/images MANIFEST_DIR=/path/to/manifests \
  OUTPUT_ROOT=/path/to/outputs bash scripts/render_all_figures.sh
```

`evaluate_all.sh` 先在 validation split 写入 `threshold_calibration.json`，测试阶段只读取该文件；它不会用 test split 校准阈值。输出按以下层次组织（目录会在真正运行时创建，下面不是实验结果）：

```text
OUTPUT_ROOT/
├── fixed_vq/{resolved_config.yaml,checkpoints/,logs/,reconstructions/}
├── shared_adaptive_pretrain/{resolved_config.yaml,checkpoints/shared_pretrain.pt,...}
├── dynamic_cfrvq_r025/ ... dynamic_cfrvq_r075/
├── static_cfrvq_192/ ... static_cfrvq_200/
├── ablation_lambda_budget_2/ ... ablation_lambda_budget_50/
└── evaluations/
    ├── <run>/{val,test}/{metrics.json,per_image.csv,reconstructions/}
    └── comparisons/<comparison>/comparison.csv
```

## 真实数据 pilot

`configs/pilot/` 提供不改变模型结构的小规模决策性 pilot：稳定选择字典序前 20 个类别，每类最多 100/20/20 个 train/val/test 图片，固定 seed 42。`data.class_limit=20` 是 manifest 生成器的显式限制，不是类别数不符时仅打印 warning 的 `data.num_classes` 声明。

必须显式提供本地路径；脚本在 `DATA_ROOT` 未设置、不存在或不是目录时立即以非零状态停止，绝不会使用随机图片、下载数据或启动正式实验：

```bash
DATA_ROOT=/path/to/local-images \
MANIFEST_DIR=/path/to/manifests \
OUTPUT_ROOT=/path/to/outputs \
DEVICE=cuda \
bash scripts/run_pilot.sh
```

默认按 GPU 显存选择 batch size 16 或 32；可通过 `PILOT_BATCH_SIZE=16|32` 固定。该运行器依次执行 fixed 8 epoch、shared coarse/full 3/5 epoch、dynamic r050 8 epoch（ramp 2）和 static-192 5 epoch，随后做端点评估、验证集阈值校准、动态测试、全量 test Token 编码/独立解码及 saved-token 评估。所有工件保存于 `OUTPUT_ROOT/pilot`；manifest 仍在 `MANIFEST_DIR/pilot`，并被记录在 `pilot_run.json`。

完成后独立检查器不训练、不重校准阈值，也不会放宽任何阈值：

```bash
python scripts/inspect_pilot.py --root "$OUTPUT_ROOT/pilot" --device "$DEVICE"
```

它写入 `pilot_health.json`、`pilot_summary.csv`、`pilot_failure_reasons.txt` 和 Token/gate/层级质量/训练健康四张图。`fail` 仅表示该 pilot 不应自动升级到正式实验；它不会修改架构或伪造结果。

端到端小型检查不需要真实 ImageNet。它创建临时三类 RGB 图片、生成 manifest，随后依次运行 pytest、fixed 两个 batch、adaptive coarse/full/dynamic 各两个 batch、Token round-trip、小型评估和分析/可视化；临时文件会被保留以便检查：

```bash
DEVICE=cpu bash scripts/smoke_test.sh
```

## 验证

```bash
python -m pytest tests/test_analysis.py -q
python -m pytest tests/test_codec_roundtrip.py tests/test_decode_without_encoder.py -q
python -m pytest tests/test_configs.py tests/test_experiment_dry_run.py -q
python -m pytest -q
```

## 提交前审计

以下命令记录环境、实际执行完整 preflight，并检查提交内容。审计 JSON 与原始
日志会写到 `audit/`，但已被 Git 忽略；它们是本机证据而不是实验结果。

```bash
python scripts/capture_environment.py
python scripts/preflight_audit.py
python scripts/check_submission.py --root . --strict
```

`check_submission.py` 将“代码/打包阻断项”和“尚无正式实验结果”分开报告。当前
`experiments/manifest.yaml` 中的条目均为 `not_run`，因此会得到
`submission_ready: false` 的 readiness notice；这不等同于测试失败，也不能据此
声称有任何图像质量或码率结果。

## 当前边界

项目可以训练固定 VQ 和 CA-CFRVQ，并可以保存、加载及独立解码 CA-CFRVQ 的离散 Token，也提供可复现的训练/评估/分析脚本。尚未实现正式熵编码、TokenPacket 之外的比特流格式或新的模型架构；理论 core bits 也不是压缩后的文件大小或实验码率结论。长程训练、阈值校准、测试评估和图表数值仍需要在目标本地数据集上实际执行。
