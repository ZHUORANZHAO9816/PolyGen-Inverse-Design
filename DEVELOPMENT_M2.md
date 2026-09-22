# PolyGen Inverse Design — Mac M2 / 16GB 可执行开发文档

## 0. 项目目标

项目名称：

**Multi-Property Conditioned Generative Modeling for Inverse Polymer Design**

目标是构建一个可以根据目标聚合物性质，生成新的 polymer p-SMILES 的模型。

核心任务：

```text
目标性质
Tg / FFV / Tc / Density / Rg
        ↓
Conditional Generator
        ↓
Polymer p-SMILES
        ↓
独立 Property Predictor
        ↓
验证生成结果是否满足目标性质
```

本项目优先保证：

1. **Mac M2 / 16GB 内存可运行**
2. **支持 Apple MPS**
3. **每一步都可单独执行**
4. **每一步都有验收标准**
5. **任何阶段失败时禁止继续下一阶段**
6. **先做最小可运行版本，再逐步升级**
7. **最终具备科研实验能力**

---

# 1. 硬件约束

开发环境：

```text
MacBook / Mac mini
Apple M2
16GB Unified Memory
Python 3.11
```

训练设备优先级：

```text
MPS > CPU
```

不依赖 NVIDIA CUDA。

设备检测逻辑：

```python
import torch

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(device)
```

---

# 2. Mac M2 训练策略

16GB 内存不适合直接训练大型 Transformer。

因此整个项目采用“小模型优先”的原则。

推荐基础配置：

```yaml
model:
  d_model: 192
  n_layers: 4
  n_heads: 6
  d_ff: 768
  dropout: 0.1
  max_length: 160

training:
  batch_size: 32
  gradient_accumulation_steps: 2
  learning_rate: 0.0003
  epochs: 10
```

如果出现内存压力：

```yaml
batch_size: 16
gradient_accumulation_steps: 4
```

再不行：

```yaml
batch_size: 8
gradient_accumulation_steps: 8
```

尽量不要通过增大 swap 强行训练。

---

# 3. 项目阶段

严格按照以下顺序执行：

```text
Phase 0 环境
↓
Phase 1 Toy Data
↓
Phase 2 数据审计
↓
Phase 3 Tokenizer
↓
Phase 4 Polymer Language Model
↓
Phase 5 Property Predictor
↓
Phase 6 Conditional Generator
↓
Phase 7 Generation Evaluation
↓
Phase 8 Multi-property
↓
Phase 9 OOD
↓
Phase 10 PI1M 预训练
↓
Phase 11 Multi-view Representation
```

每个 Phase 均有：

```text
输入
执行命令
预期输出
验收条件
```

---

# 4. 项目目录

创建：

```text
polygen-inverse-design/
│
├── README.md
├── DEVELOPMENT_M2.md
├── pyproject.toml
├── Makefile
│
├── configs/
│   ├── smoke.yaml
│   ├── lm_m2.yaml
│   ├── predictor.yaml
│   ├── conditional_m2.yaml
│   └── ood.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── toy/
│
├── external/
│
├── artifacts/
│
├── checkpoints/
│
├── results/
│   ├── tables/
│   ├── figures/
│   ├── generations/
│   └── experiments/
│
├── scripts/
│   ├── check_device.py
│   ├── create_toy_data.py
│   ├── audit_dataset.py
│   ├── prepare_pi1m.py
│   ├── prepare_properties.py
│   ├── train_tokenizer.py
│   ├── train_lm.py
│   ├── train_predictor.py
│   ├── train_conditional.py
│   ├── generate.py
│   ├── evaluate_generation.py
│   └── make_ood_split.py
│
├── src/
│   └── polygen/
│       ├── data/
│       ├── chemistry/
│       ├── models/
│       ├── training/
│       └── evaluation/
│
└── tests/
    ├── test_device.py
    ├── test_tokenizer.py
    ├── test_dataset.py
    ├── test_rdkit.py
    ├── test_model.py
    ├── test_predictor.py
    └── test_generation.py
```

---

# 5. Phase 0 — 创建开发环境

## 目标

确认：

```text
Python 正常
PyTorch 正常
MPS 正常
RDKit 正常
pytest 正常
```

## 5.1 创建环境

执行：

```bash
mkdir polygen-inverse-design
cd polygen-inverse-design

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

---

## 5.2 安装依赖

先安装：

```bash
pip install torch
pip install numpy pandas scikit-learn matplotlib pyyaml tqdm pytest
pip install rdkit
pip install xgboost
```

验证：

```bash
python -c "import torch, rdkit, pandas, sklearn; print('imports ok')"
```

预期：

```text
imports ok
```

---

## 5.3 MPS 检测

创建：

```text
scripts/check_device.py
```

内容：

```python
import torch

print("PyTorch:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

x = torch.randn(1000, 1000, device=device)
y = x @ x

print("Device:", device)
print("Tensor:", y.shape)
```

运行：

```bash
python scripts/check_device.py
```

## 验收

必须看到：

```text
MPS available: True
Device: mps
Tensor: torch.Size([1000, 1000])
```

如果 MPS=False：

允许暂时使用 CPU，但必须先记录原因。

---

# 6. Phase 1 — Toy Dataset

真实数据之前，先用 toy data 验证完整工程。

## 目标

确认：

```text
CSV 读取
SMILES 读取
property 读取
train/valid/test 划分
```

## 6.1 创建 toy data

生成：

```text
data/toy/toy_polymers.csv
```

格式：

```csv
smiles,Tg,FFV,Tc,Density,Rg
[*]CC[*],100,0.20,0.15,1.05,8.2
[*]CCC[*],110,0.22,0.14,1.02,8.7
```

至少：

```text
500 rows
```

执行：

```bash
python scripts/create_toy_data.py
```

---

## 6.2 检查数据

执行：

```bash
python - <<'PY'
import pandas as pd

df = pd.read_csv("data/toy/toy_polymers.csv")

print(df.head())
print(df.shape)
print(df.isna().sum())
PY
```

预期：

```text
rows >= 500
columns = 6
```

## Gate 1

只有满足以下条件才能继续：

```text
[PASS] CSV exists
[PASS] rows >= 500
[PASS] required columns exist
[PASS] no parser error
```

---

# 7. Phase 2 — 数据审计

实现：

```text
scripts/audit_dataset.py
```

输出：

```text
样本数
unique SMILES
duplicate 数
missing labels
property mean/std/min/max
property coverage
joint property coverage
```

执行：

```bash
python scripts/audit_dataset.py \
  --input data/toy/toy_polymers.csv
```

输出文件：

```text
results/tables/toy_audit.csv
results/tables/property_coverage.csv
```

---

## 7.1 Property Coverage Matrix

例如：

```text
          Tg  FFV  Tc  Density  Rg
Tg         -  420 390     410   380
FFV      420   -  370     400   360
...
```

后续多性质任务优先选择 joint coverage 最大的 property pair。

---

## Gate 2

必须：

```text
[PASS] audit script runs
[PASS] coverage matrix generated
[PASS] no silent NaN crash
```

---

# 8. Phase 3 — Polymer Tokenizer

目标：

```text
p-SMILES
↓
tokens
↓
ids
↓
decode
↓
原字符串
```

特殊 token：

```text
<PAD>
<BOS>
<EOS>
<UNK>
```

不要使用简单字符 tokenizer。

必须识别：

```text
Cl
Br
[*]
[NH+]
(
)
=
#
```

---

## 8.1 Tokenizer Test

要求：

```python
s = "[*]CC(C)O[*]"
assert tokenizer.decode(tokenizer.encode(s)) == s
```

运行：

```bash
pytest tests/test_tokenizer.py -q
```

## Gate 3

必须：

```text
all tokenizer tests passed
```

---

# 9. Phase 4 — Polymer Language Model

先训练无条件 Polymer LM。

目标：

```text
学习合法 polymer 字符串分布
```

模型：

```text
Decoder-only Transformer
```

M2 默认配置：

```yaml
seed: 42
device: mps

model:
  d_model: 192
  n_layers: 4
  n_heads: 6
  d_ff: 768
  dropout: 0.1
  max_length: 160

training:
  batch_size: 32
  gradient_accumulation_steps: 2
  epochs: 10
  learning_rate: 0.0003
  num_workers: 0
```

Mac 上：

```text
num_workers = 0
```

优先保证稳定。

---

## 9.1 Smoke Training

先运行：

```bash
python scripts/train_lm.py \
  --config configs/smoke.yaml
```

smoke.yaml：

```yaml
max_samples: 300
epochs: 2
batch_size: 8

model:
  d_model: 96
  n_layers: 2
  n_heads: 4
  d_ff: 384
  max_length: 96
```

---

## 验收

记录：

```text
initial_loss
final_loss
```

必须：

```text
final_loss < initial_loss
```

并成功生成：

```text
checkpoints/lm_smoke.pt
```

---

## 9.2 Generation Smoke Test

执行：

```bash
python scripts/generate.py \
  --checkpoint checkpoints/lm_smoke.pt \
  --num-samples 20
```

预期：

```text
20 条字符串
程序不 crash
```

注意：

此阶段不要求化学有效率高。

---

## Gate 4

```text
[PASS] loss decreases
[PASS] checkpoint saved
[PASS] generation returns 20 strings
```

---

# 10. Phase 5 — Property Predictor

生成模型最终必须由独立 property predictor 检验。

第一版不要上 GNN。

优先：

```text
RDKit descriptors
+
Morgan fingerprint
+
XGBoost / RandomForest
```

原因：

```text
小数据更稳定
Mac 训练快
适合作为 independent oracle
```

---

## 10.1 Train

执行：

```bash
python scripts/train_predictor.py \
  --config configs/predictor.yaml
```

输出：

```text
checkpoints/property_predictors/
results/tables/property_prediction.csv
```

报告：

```text
MAE
RMSE
R²
```

例如：

```text
Property   MAE    RMSE   R2
Tg
FFV
Tc
Density
Rg
```

---

## Gate 5

核心性质至少要求：

```text
R² > 0
```

如果：

```text
R² <= 0
```

禁止把该性质用于 generation evaluation。

---

# 11. Phase 6 — Conditional Generator

现在开始核心任务。

输入：

```text
Property Vector
+
Property Mask
+
p-SMILES
```

例如：

```text
values:
[Tg, FFV, Tc, Density, Rg]

mask:
[1, 0, 0, 1, 0]
```

表示：

```text
只对 Tg + Density 进行条件生成
```

---

## 11.1 Property 标准化

必须只在 train set 上计算：

```text
mean
std
```

然后：

```text
z = (x - mean) / std
```

保存：

```text
artifacts/property_scaler.json
```

validation/test 禁止重新拟合 scaler。

---

## 11.2 Property Encoder

使用轻量 MLP：

```text
input:
10 dims
=
5 values + 5 mask
```

网络：

```text
10
↓
128
↓
192
```

输出和 Transformer 的：

```text
d_model = 192
```

一致。

---

## 11.3 Conditioning

第一版使用：

```text
Prefix Conditioning
```

结构：

```text
Property Embedding
<BOS>
polymer tokens...
```

---

## 11.4 Condition Dropout

训练时随机移除一部分 property 条件。

例如：

```text
原始：
Tg + Density + FFV

随机：
Tg
Tg + Density
Density + FFV
Tg + FFV + Density
```

目的：

```text
一个模型支持任意 property subset
```

---

## 11.5 M2 配置

```yaml
model:
  d_model: 192
  n_layers: 4
  n_heads: 6
  d_ff: 768
  max_length: 160

training:
  batch_size: 16
  gradient_accumulation_steps: 4
  epochs: 15
  lr: 0.0001
```

如果内存稳定，可以改：

```text
batch_size = 32
grad_accum = 2
```

---

## 11.6 Fine-tuning

初始化：

```text
Phase 4 pretrained LM checkpoint
```

执行：

```bash
python scripts/train_conditional.py \
  --config configs/conditional_m2.yaml
```

输出：

```text
checkpoints/conditional_best.pt
```

---

## Gate 6

必须：

```text
training loss decreases
validation loss does not diverge
checkpoint generated
```

---

# 12. Phase 7 — 条件生成

输入示例：

```bash
python scripts/generate.py \
  --checkpoint checkpoints/conditional_best.pt \
  --target Tg=150 \
  --target Density=1.10 \
  --num-samples 100
```

输出：

```text
results/generations/run_001.csv
```

格式：

```csv
smiles,target_Tg,target_Density,pred_Tg,pred_Density,valid,unique,novel
```

---

# 13. Phase 8 — Generation Evaluation

计算：

## 13.1 Validity

```text
合法结构 / 总生成数
```

## 13.2 Uniqueness

```text
unique valid / valid
```

## 13.3 Novelty

```text
训练集中未出现 / valid
```

## 13.4 Property MAE

```text
|predicted - target|
```

## 13.5 Success Rate

例如：

```text
Tg tolerance = ±20
Density tolerance = ±0.10
```

必须同时满足：

```text
Tg success
AND
Density success
```

---

## 13.6 Diversity

使用：

```text
Morgan fingerprints
Tanimoto similarity
```

定义：

```text
Diversity = 1 - mean_pairwise_similarity
```

---

## 执行

```bash
python scripts/evaluate_generation.py \
  --input results/generations/run_001.csv
```

输出：

```text
results/tables/generation_metrics.csv
```

---

## Gate 7

至少产生：

```text
Validity
Uniqueness
Novelty
Property MAE
Success Rate
Diversity
```

六个指标。

---

# 14. Phase 9 — Multi-property Experiment

第一版只做两个 property。

不要直接上 5 个。

由 Phase 2 自动选择：

```text
joint coverage 最大的 property pair
```

优先候选：

```text
Tg + Density
```

如果数据不足：

自动选择其他 pair。

---

## 对比实验

至少：

```text
Baseline 0:
Random Retrieval

Baseline 1:
Unconditional LM

Baseline 2:
Single-property Conditional LM

Proposed:
Multi-property Conditional LM
```

---

## 输出

```text
results/tables/baseline_comparison.csv
```

---

# 15. Phase 10 — OOD Experiment

这是科研价值开始明显提高的阶段。

选择：

```text
Property A
Property B
```

分别划分：

```text
low
middle
high
```

得到：

```text
3 × 3 = 9 个区域
```

例如：

```text
High Tg + Low Density
```

作为 holdout。

从训练集中完全删除。

---

## 训练

```bash
python scripts/make_ood_split.py \
  --property-a Tg \
  --property-b Density \
  --holdout high-low
```

必须输出：

```text
train.csv
valid.csv
test_ood.csv
```

---

## 防止数据泄漏

运行：

```bash
python scripts/check_ood_leakage.py
```

必须：

```text
OOD overlap = 0
```

---

## 生成

要求模型生成：

```text
High Tg
+
Low Density
```

然后检验：

```text
Success Rate
Novelty
Diversity
```

---

# 16. Phase 11 — PI1M 数据

前面的所有代码跑通以后再上 PI1M。

目的：

```text
预训练 polymer generative prior
```

不要第一天就用 100 万条数据训练。

---

## 16.1 数据量逐级增加

Mac M2 / 16GB 推荐：

### Stage A

```text
10,000 samples
```

### Stage B

```text
50,000 samples
```

### Stage C

```text
100,000 samples
```

### Stage D

如果速度和内存可接受：

```text
250,000 samples
```

不建议 Mac 本地直接追求完整：

```text
1,000,000
```

除非实际训练速度可以接受。

科研第一版：

```text
100k–250k
```

已经足够做 generative prior 验证。

---

# 17. Mac M2 内存优化

必须遵守。

## 17.1 最大序列长度

先统计：

```text
p50
p90
p95
p99
```

SMILES length。

默认使用：

```text
max_length = min(p95, 160)
```

不要无脑设置：

```text
512
```

---

## 17.2 Dynamic Padding

每个 batch：

```text
只 pad 到当前 batch 最长序列
```

不要全部 pad 到 max_length。

---

## 17.3 Batch Size

推荐：

```text
32
```

OOM：

```text
16
```

再 OOM：

```text
8
```

配合 gradient accumulation。

---

## 17.4 Gradient Accumulation

例如：

```text
batch_size = 8
grad_accumulation = 8
```

有效 batch：

```text
64
```

---

## 17.5 MPS 注意

避免大量：

```text
float64
```

统一：

```text
float32
```

MPS 下某些操作兼容性不足时：

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

注意：

fallback 会让不支持的算子回 CPU，速度会下降。

仅在遇到 MPS 算子问题时使用。

---

# 18. 首轮模型规模建议

## Tiny

用于测试：

```text
d_model 96
layers 2
heads 4
parameters ~1–3M
```

---

## Base-M2

正式第一版：

```text
d_model 192
layers 4
heads 6
parameters ~5–10M
```

这是最推荐配置。

---

## Medium-M2

确认内存和速度允许后：

```text
d_model 256
layers 6
heads 8
parameters ~15–25M
```

第一轮科研实验不必上 Medium。

---

# 19. 自动资源监测

训练脚本每隔固定 step 打印：

```text
step
loss
learning rate
samples/sec
elapsed time
device
```

Mac 可额外人工观察：

```bash
top -o mem
```

或 Activity Monitor。

如果出现：

```text
Swap Used 持续高速增加
```

优先减：

```text
batch_size
max_length
d_model
```

而不是继续训练。

---

# 20. Smoke Test 一键执行

最终必须支持：

```bash
make smoke
```

执行：

```text
1. check_device
2. create_toy_data
3. audit_dataset
4. tokenizer tests
5. train tiny LM
6. train tiny property predictor
7. train tiny conditional model
8. generate 20 samples
9. evaluate
10. pytest
```

所有环节必须能在：

```text
Mac M2 CPU/MPS
```

完成。

---

# 21. 正式训练顺序

第一次完整开发：

```bash
make smoke
```

通过后：

```bash
make toy-lm
```

然后：

```bash
make toy-predictor
```

然后：

```bash
make toy-conditional
```

然后：

```bash
make toy-evaluate
```

全部通过以后：

```bash
make real-data
```

然后：

```bash
make real-predictor
```

然后：

```bash
make real-conditional
```

最后：

```bash
make real-evaluate
```

禁止：

```text
环境一搭好就直接运行 full training
```

---

# 22. 实验可重复性

固定：

```text
seed = 42
```

最终实验：

```text
42
123
2026
```

三组 seed。

报告：

```text
mean ± std
```

---

# 23. Checkpoint 策略

Mac 磁盘也要控制。

只保存：

```text
last.pt
best.pt
```

不要每个 epoch 保存。

best 根据：

```text
validation loss
```

或者后期：

```text
property-conditioned validation metric
```

决定。

---

# 24. 第一版科研目标

不要一上来追求复杂 chemistry。

第一版论文问题：

> **Can a lightweight generative model perform multi-property conditioned inverse polymer design and generalize toward unseen property combinations?**

对应实验：

```text
PI1M pretraining
+
Conditional Transformer
+
Multi-property conditioning
+
Independent property oracle
+
OOD property combination
```

---

# 25. 第二版创新方向

完成第一版后再加入：

```text
Polymer Graph
+
p-SMILES
```

模型：

```text
Graph
 ↓
GNN
 ↓
z_graph

p-SMILES
 ↓
Transformer
 ↓
z_text

z_graph ↔ z_text
      ↓
Contrastive Learning
```

再检验：

```text
是否改善 multi-property generation
是否改善 OOD generalization
```

---

# 26. 暂时不要做

第一阶段不要加入：

```text
Diffusion
RL
MD
DFT
Solid Polymer Electrolyte
Synthesis prediction
Agent
LLM
```

这些会明显增加项目复杂度。

当前核心问题：

```text
property-conditioned polymer generation
```

---

# 27. Codex 执行原则

每次只让 Codex 做一个 Phase。

例如第一条命令：

```text
严格按照 DEVELOPMENT_M2.md 工作。

现在只执行 Phase 0。

要求：
1. 创建必要目录和文件。
2. 实际安装/检查依赖。
3. 实际运行 MPS 检测。
4. 创建对应 pytest。
5. 实际运行测试。
6. 如果测试失败，先修复。
7. 不允许进入 Phase 1。
8. 最后列出：
   - 修改的文件
   - 执行的命令
   - 测试结果
   - 当前是否通过 Gate 0
```

Phase 0 完成以后再下：

```text
现在只执行 Phase 1。
```

---

# 28. 推荐 Codex 顺序

```text
Prompt 1 → Phase 0
Prompt 2 → Phase 1
Prompt 3 → Phase 2
Prompt 4 → Phase 3
Prompt 5 → Phase 4 Smoke
Prompt 6 → Phase 5
Prompt 7 → Phase 6
Prompt 8 → Phase 7
Prompt 9 → Phase 8
Prompt 10 → Phase 9
Prompt 11 → Phase 10
Prompt 12 → PI1M
```

这样出现错误时非常容易定位。

---

# 29. 最小成功标准

当系统支持：

```bash
python scripts/generate.py \
  --target Tg=150 \
  --target Density=1.10 \
  --num-samples 100
```

并生成：

```text
100 candidate polymers
```

同时自动输出：

```text
Validity
Uniqueness
Novelty
Predicted properties
Property error
Success rate
Diversity
```

则：

```text
MVP 完成
```

---

# 30. Research Version 成功标准

完成：

```text
PI1M 预训练
+
真实 property data
+
multi-property conditioning
+
independent property oracle
+
OOD holdout
+
baseline comparison
+
3 random seeds
```

即可进入：

```text
论文实验阶段
```

---

# 31. 开发过程中的核心原则

永远遵循：

```text
先小数据
↓
先小模型
↓
先测试
↓
先跑通
↓
再扩大
```

不要：

```text
先上百万数据
+
大 Transformer
+
五个 property
+
各种复杂模块
```

Mac M2 / 16GB 完全可以承担这个项目的第一版训练与科研实验，但前提是控制模型规模和数据规模，并严格按阶段推进。
