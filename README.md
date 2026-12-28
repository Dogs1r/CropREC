# CropREC: Balancing Detail and Context for Referring Expression Comprehension

> **Where to Look Closer: Balancing Detail and Context for Referring Expression Comprehension**  
> 在冻结 VLM（`Qwen/Qwen3.5-4B`）与严格控制总视觉 Token 预算的条件下，系统探索如何利用低分辨率全图粗定位选择高分辨率局部观察区域，平衡**目标自身细节分辨率（Detail）**与**消除空间歧义所需上下文（Context）**，并统一对比显式裁剪规则、V\* 引导视觉搜索与 CropVLM 轻量学习选择器。

---

## 核心框架（Two-Stage Coarse-to-Fine Pipeline）

```text
原图 I + 指代表达 T + 总视觉预算 B_total
  │
  ├─► [Stage 1: 低分全图粗定位] 冻结 Qwen3.5-4B (预算 B_g)
  │        └─► 输出 Top-K 粗候选框 + 空间参照物框（JSON + 鲁棒容错解析）
  │
  ├─► [★ 可插拔区域选择器: BaseRegionSelector]
  │        ├─ 显式规则族：固定倍率 / 多候选并集 / 关系启发式 / 双视野分预算
  │        ├─ V* 嫁接族（Phase 2）：轻量语言引导视觉搜索 + VWM
  │        └─ CropVLM 嫁接族（Phase 2）：轻量学习裁剪器（SFT → GRPO）
  │
  └─► [Stage 2: 高密局部细定位] 冻结 Qwen3.5-4B (剩余预算 B_l, 累计 ≤ B_total)
           └─► 局部预测框 → 确定性仿射反变换回原图坐标系 → 最终框 b_hat
```

**核心工程特性**：
* **真实视觉 Token 双向审计**：按 `patch_size × merge_size`（Qwen3.5 为 $32 \times 32 = 1024$ 像素/token）预先独立缩放并关闭 processor 二次缩放，基于 `image_grid_thw` 与 `input_ids` 图像占位符交叉核验真实消耗。
* **严格累计预算口径**：所有多阶段方法按 $B_{\text{total}} = B_{\text{stage1}} + B_{\text{stage2}}$ 严格计账，缓存仅加速运行、不隐藏预算。
* **统一插拔接口**：第二阶段任意方法只需继承 `src/selectors/base.py` 的 `BaseRegionSelector`，通过 `Runner.run(..., selector=...)` 无缝接入。
* **断点续跑与严格防泄露**：逐样本 JSONL 落盘与断电修复；2,000 条 RoboRefIt 确定性划分为严格互斥的 `train (1200) / val (250) / eval (500) / sanity (50)`。

---

## 阶段性实验结果速览

### 1. 第一阶段基座与显式规则分析（500 条标准集，`outputs/` 归档）
* 局部裁剪理论天花板：`oracle_gt_crop (512)` 达到 **`0.940 Acc@0.5 / 0.890 Acc@0.75`**，大幅超越不限预算全图 `single_stage_high_res (1280)`（`0.866 / 0.852`），验证了**局部放大排除杂乱干扰的显著上限潜力**。
* 同时定位到原 `640×480` 图像原生仅需 `300` tokens（512/768 会触发全图超分）及 Stage 1 参照物解析漏检等问题，并已在 v2 校准配置中完成修复。

![倍率与分桶权衡](docs/figures/tradeoff_scale_vs_slice.png)
![预算与准确率曲线](docs/figures/budget_vs_acc.png)

### 2. v2 校准基座实测验证（50 条冒烟集，紧预算 `64 → 192`，禁止全图超分）

| 方法 | 真实平均 Tokens | Acc@0.5 | Acc@0.75 | mIoU | 解析失败率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `single_stage_low_res (64)` | 63.0 | 0.420 | 0.080 | 0.386 | 0.020 |
| `single_stage_same_budget (192)` | 192.0 | 0.720 | 0.500 | 0.617 | 0.000 |
| `single_stage_native (300, 640×480)` | 300.0 | 0.840 | 0.660 | 0.723 | 0.000 |
| `fixed_1.8 (192, local_only)` | 186.9 | **0.720** | 0.420 | 0.597 | **0.000** |
| `fixed_1.8 (192, local_and_global)` | 188.6 | 0.520 | 0.120 | 0.475 | 0.020 |

> 修复后 Stage 1 解析失败率降至 `0.0%`，`reference_objects` 提取率提升至 `46.0%`（5.2×），双图 `local_and_global` 较旧版 `0.040` 修复 13 倍，且 `local_only` 两阶段在紧预算下从 `0.440` 拉升至 `0.720` 直接追平同预算全图。

### 3. 典型可视化案例（绿框=GT，蓝框=Stage 1 粗定位，黄框=裁剪框，红框=最终预测）

* **扩裁纠错（`fixed_1.2` 错 → `fixed_3.5` 救回至 `IoU=0.918`）**：
  ![扩裁纠错案例](docs/figures/case_expanded_corrected_thermometer.jpg)
* **紧裁保细节（`fixed_1.2` 达 `IoU=0.962` → `fixed_3.5` 稀释畸变跌至 `0.273`）**：
  ![紧裁保细节案例](docs/figures/case_tight_corrected_glue_stick.jpg)
* **数据集标注噪声发现（模型准确框出网球，原始 GT 错标在记号笔上）**：
  ![数据噪声案例](docs/figures/case_noisy_gt_tennis_ball.jpg)

---

## 快速开始

### 1. 环境准备
推荐 Python 3.12 + 支持当前 GPU 的 CUDA 版 PyTorch（本机实测 RTX 5080 16GB + `Qwen/Qwen3.5-4B` BF16 显存峰值约 **9.2 GB**）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 运行单元测试
```bash
.venv/bin/pytest -v
```

### 3. 运行实验流水线（推荐基于 v2 校准配置）
模型权重（`Qwen/Qwen3.5-4B`）与数据集（`IffYuan/Roborefit`）默认未提交至仓库，首次运行会自动从 Hugging Face 拉取到 `data/`（或按配置指向本地缓存）：

```bash
.venv/bin/python scripts/00_check_env_and_data.py configs/phase1_v2_calibrated.yaml
.venv/bin/python scripts/01_sanity_check_50.py configs/phase1_v2_calibrated.yaml
.venv/bin/python scripts/02_run_baselines.py configs/phase1_v2_calibrated.yaml
.venv/bin/python scripts/03_run_explicit_rules.py configs/phase1_v2_calibrated.yaml
.venv/bin/python scripts/04_summarize_phase1.py configs/phase1_v2_calibrated.yaml
```

---

## 目录结构

```text
.
├── configs/
│   ├── phase1_default.yaml         # 第一阶段原始配置（512 主预算）
│   └── phase1_v2_calibrated.yaml   # v2 校准配置（紧预算 128/192/256 + 互斥 train/val/eval）
├── docs/
│   └── figures/                    # 精选曲线图与定性可视化案例
├── src/
│   ├── data/                       # RoboRefIt 数据加载、坐标自检与 Detail/Context 分桶
│   ├── vlm/                        # Qwen3.5/Qwen3-VL 冻结封装、Token 审计与鲁棒解析
│   ├── selectors/                  # BaseRegionSelector 接口、显式规则族与 Oracle
│   ├── pipeline/                   # 两阶段统一 Runner、断点续跑与几何坐标变换
│   └── eval/                       # Acc@0.5/0.75、mIoU、覆盖率、误差拆解与可视化
├── scripts/                        # Step 0 ~ Step 4 实验入口脚本
├── tests/                          # 33 项契约与几何单元测试
├── MODEL_AND_VRAM_ANALYSIS.md      # 2026 主流开源 VLM 选型与显存评估
├── PHASE1_WORK_GUIDE.md            # 第一阶段工程规格书
└── PHASE2_WORK_GUIDE.md            # 第二阶段（嫁接 V* 与 CropVLM）开发与实验指南
```

---

## CropVLM 实验（Phase 2）

冻结 Qwen3.5-4B，在 192 个视觉 token 的上限下，500 条评测表达的 Acc@0.5 分别为全图 75.8%、固定 1.8 倍裁剪 67.0%、离散 GRPO 70.0%、连续 GRPO 71.2%。固定倍率和策略均在验证集选定。排除训练或验证中出现过的图片后，连续策略相对固定裁剪的优势消失。详细结果及基于 250 条验证表达的误差诊断见下列文档。

- [训练、接入和复现](docs/CROPVLM_B.md)
- [主评测、消融与统计区间](docs/CROPVLM_RESULTS.md)
- [粗定位、视觉预算与全图上下文诊断](docs/CROPVLM_DIAGNOSIS.md)

## 后续工作（Phase 2）

详见 **[PHASE2_WORK_GUIDE.md](PHASE2_WORK_GUIDE.md)**：
1. 在 `outputs_v2/` 下补齐紧预算（`128 / 192 / 256`）全量基线与 `bg=64 vs 96` 粗定位预算消融；
2. 嫁接 **`VStarLiteSelector`**（轻量 SigLIP/CLIP 引导两层视觉搜索 + VWM）；
3. 在相同推理环境与预算下，将已训练的离散和连续 CropVLM 选择器纳入统一横评。
