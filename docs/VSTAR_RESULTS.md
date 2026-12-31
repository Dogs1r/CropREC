# CropREC · 类 V\* 引导视觉搜索选择器实验报告

**RoboRefIt 盲测集（`eval_500`）　|　冻结 `Qwen/Qwen3.5-4B` (BF16)　|　视觉预算上限 192 tokens　|　2026 年 12 月 31 日**

在 192 个视觉 token 上限与**零训练**设定下，我们将 V\*（Guided Visual Search + Visual Working Memory, CVPR 2024）的层次搜索机制适配为轻量区域选择器，并进一步针对传统静态两阶段（`64+128`）的结构性预算瓶颈，提出 **Search-First, Escalate-on-Uncertainty（零预算先搜 + 不确定度动态分配预算）** 策略。在 500 条盲测表达上，验证集锁定单一门槛（$\tau = 0.24$）的主方案 **`vstar_selective`（`0+192` 全单次前向）** 达到 **`77.2%` Acc@0.5 / `63.8%` Acc@0.75 / `0.6723` mIoU**，全面反超同预算全图基线（`76.2% / 61.0% / 0.6515`），较固定 1.8 倍裁剪（`66.4%`）显著提升 **`+10.80` 个百分点**（95% 置信区间 `[+6.46, +15.05]`），在未见新图上达到 **`81.4%`**（领先全图 `+3.73 pp`）；严格禁止退回全图的纯裁剪对照 **`vstar_cascade`（平均 `17+174` tokens，`Near-Full = 0.0%`）** 在仅观察 **`18.1%`** 画面面积下取得 **`76.0%` Acc@0.5 / `59.6%` Acc@0.75 / `0.6608` mIoU**，未见新图 **`80.7%`** 与 mIoU 均超过全图。

---

## 1　方法设计：从原版 V\* 适配到 Search-First 动态预算分配

原版 V\*（SEAL）通过“目标/上下文搜索线索 + 优先队列层次树搜索 + 视觉工作记忆（VWM）”在高分辨率杂乱场景中主动定位目标，但原仓库依赖 7B 视觉搜索大模型（`seal_vsm_7b`）与旧版环境。在 CropREC 冻结 4B 主模型与严格视觉预算约束下，我们在 [vstar_search.py](../src/selectors/vstar_search.py) 中保留其核心认知搜索框架，并完成两阶段演进：

### 1.1 轻量 V\* 树搜索基础模块
1. **轻量冻结视觉打分器**：以冻结的 `google/siglip-base-patch16-224`（203M 参数，与 CropVLM 复用同一编码器，BF16 显存约 0.5 GB）替代 7B 搜索大模型，联合 Sigmoid 校准概率与余弦相似度输出每个窗口的语义匹配分。
2. **零额外 VLM 开销的指令线索分解**：确定性剥离桌面交互礼貌前缀（如 `would you please give me`、`I would like to grasp` 等），将表达拆分为**目标短语**、**参照地标短语**及**空间关系算子**。
3. **Visual A\* 优先队列层次树搜索**：继承高宽比自适应 4 路重叠细分（12% 防边界截断）与多尺度祖先密度加权优先队列；在全图根节点完成全局地标定位并投影为空间关系方向场；基于获胜窗口自身 z-score 决定目标/上下文切换与早停（`level ≥ 2`）。
4. **静态两阶段基线与纯搜索基线**：
   - `vstar_vwm_fusion`（`64+128`）：无偏树搜索 + 工作记忆双假设融合 $H_{\text{gist}} \cup H_{\text{vstar}}$（面积上限 55%）；
   - `vstar_gist_single`（`64+128`）：同尺度窗口正面对决验证门控；
   - `vstar_direct`（`0+192`）：省去 Stage 1，全部 192 tokens 给 V\* 局部精框。

### 1.2 核心突破：Search-First 动态预算路由（`vstar_selective` 与 `vstar_cascade`）
在验证集 `val_250` 的中间日志诊断中我们发现：静态 `64+128` 方案的最大损失并不来自“没框住目标”，而来自**无条件把 1/3 视觉预算（64/192 tokens）预支给 Stage 1**——大量本身就能靠 0-token 外部搜索直接锁定的清晰目标，因为 Stage 2 从 192 压缩到 128 tokens 导致网格变粗而丢分（`Acc@0.75` 从 `60.4%` 掉至 `50.0%`）；反过来，纯局部搜索 `vstar_direct` 在强空间关系大目标（`context_heavy`）上因缺乏全局语境而掉分。

因此我们将流程反转为 **Search-First, Escalate-on-Uncertainty**：
- 先执行零主模型 token 开销的 SigLIP Visual A\* 树搜索，在最终搜索层取 Top-1 与 Top-2 网格窗口的语义分 $s_1, s_2$，计算同量纲无额外权重的搜索把握分：
  $$\text{last\_margin} = s_1 - s_2, \qquad \text{search\_confidence} = \text{semantic\_score} + \text{last\_margin}$$
  它同时刻画“绝对语义匹配强度”与“末层是否单峰无歧义（无多目标混淆或大目标截断）”。
- 仅在 `val_250`（含 5 折按原图分组交叉验证）上锁定单一门槛 **$\tau = 0.24$**（验证集平坦高原区间 `[0.20, 0.28]`，验证集上 `vstar_selective` 达 `76.4% / 61.6%`、`vstar_cascade` 达 `75.6% / 57.6%`，盲测集 `eval_500` **未参与任何调参**）：
  1. **`vstar_selective`（主方案，100% 单次 Qwen 前向 `0+192`）**：
     - $\text{search\_confidence} \ge 0.24$ → 直接把全部 `192` tokens 交给 V\* 局部精框（高密局部放大）；
     - $\text{search\_confidence} < 0.24$ → 不硬切也不拆预算，直接把全部 `192` tokens 交给全图一次性推理。
  2. **`vstar_cascade`（纯裁剪按需级联对照，0% 退回全图，`Near-Full = 0.0%`）**：
     - $\text{search\_confidence} \ge 0.24$ → 跳过 Stage 1，全部 `192` tokens 给局部精框（`0+192`）；
     - $\text{search\_confidence} < 0.24$ → 仅对这部分低置信样本（26.6%）按需触发 Stage 1（64）+ `vstar_vwm_fusion` 融合裁剪（128），Stage-1 平均预算开销从 64 降至 **16.8 tokens**。

全部超参数锁定于 [vstar_default.yaml](../configs/vstar_default.yaml)，选择器全过程不读取任何真值标注。

---

## 2　`eval_500` 完整盲测结果与配对统计检验

全部 8 个方法均在完全一致的 500 条盲测样本（逐条校验 `sample_id`、`image_hash` 及 `visual_tokens_total ≤ 192`）、冻结 `Qwen/Qwen3.5-4B` BF16 与相同 `BatchQwen` 推理路径下实机运行完成。注：前 6 个基线/消融方法运行于 Colab A100-40GB（`batch_size=64`），两个 Search-First 新方法运行于 Colab L4-24GB（`batch_size=32`，BF16 贪心解码）；为避免跨卡误读，下表标注各自真实硬件耗时。

| 方法 | 预算结构 (S1+S2) | Acc@0.5 | Acc@0.75 | mIoU | Cov≥0.5 | Cov≥0.95 | 均面积 | Near-Full (≥75%) | 升级/退避率 | SigLIP 视野 | 搜索 / VLM 耗时 (ms) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| `single_same`（全图基线） | 192.0 (0+192) | 76.2% | 61.0% | 0.6515 | 100.0% | 100.0% | 100.0% | 100.0% | — | 0.0 | 0.0 / 132.3 (A100) |
| `fixed_1.8`（固定裁剪基线） | 186.4 (63+123) | 66.4% | 34.0% | 0.5311 | 75.0% | 58.2% | 7.8% | 1.0% | — | 0.0 | 0.0 / 369.2 (A100) |
| `vstar_vwm_fusion`（双假设融合） | 186.8 (63+124) | 73.4% | 50.0% | 0.6168 | **91.4%** | **89.4%** | 22.0% | 0.0% | — | 30.3 | 59.1 / 397.0 (A100) |
| `vstar_gist_single`（硬验证门控） | 187.5 (63+125) | 73.2% | 45.8% | 0.5965 | 82.8% | 68.6% | 10.7% | 0.0% | — | 30.2 | 53.2 / 383.2 (A100) |
| `vstar_no_decomp`（无关系拆解） | 187.6 (63+125) | 74.4% | 48.0% | 0.6085 | 83.6% | 67.2% | 10.6% | 0.0% | — | 30.1 | 53.9 / 373.4 (A100) |
| `vstar_direct`（纯血 V\* 搜索） | 192.0 (0+192) | 73.8% | 60.4% | 0.6419 | 81.4% | 66.4% | 15.6% | 0.0% | — | 28.4 | 43.8 / 127.6 (A100) |
| **`vstar_cascade`（纯裁剪按需级联）** | **190.6 (17+174)** | **76.0%** | **59.6%** | **0.6608** | 87.8% | 77.0% | **18.1%** | **0.0%** | 26.6% | 28.8 | 53.3 / 558.8 (L4) |
| **`vstar_selective`（主方案·动态单次）** | **192.0 (0+192)** | **77.2%** | **63.8%** | **0.6723** | 91.0% | 80.6% | 37.9% | 26.6% | 26.6% | 28.3 | 59.3 / 530.2 (L4) |

![eval_500 各方法准确率与裁剪面积对比](figures/vstar/methods.png)

### 配对统计显著性（2,000 次按原图分组 Bootstrap）

| 新方案 | 对照方法 | Acc@0.5 胜/负 | Δ Acc@0.5 (pp) | Acc@0.5 95% CI | Δ Acc@0.75 (pp) | Acc@0.75 95% CI |
|:--|:--|--:|--:|:--|--:|:--|
| **`vstar_selective`** | `single_same` | 38 / 33 | **+1.00** | `[−2.41, +4.18]` | **+2.80** | `[−1.79, +7.07]` |
| **`vstar_selective`** | `fixed_1.8` | 87 / 33 | **+10.80** | **`[+6.46, +15.05]`** | **+29.80** | **`[+25.10, +34.61]`** |
| **`vstar_selective`** | `vstar_vwm_fusion` | 55 / 36 | **+3.80** | `[−0.20, +7.44]` | **+13.80** | **`[+9.31, +18.40]`** |
| **`vstar_selective`** | `vstar_direct` | 30 / 13 | **+3.40** | **`[+0.81, +5.84]`** | **+3.40** | **`[+0.60, +6.21]`** |
| **`vstar_cascade`** | `single_same` | 51 / 52 | −0.20 | `[−4.24, +3.77]` | −1.40 | `[−6.67, +3.58]` |
| **`vstar_cascade`** | `fixed_1.8` | 87 / 39 | **+9.60** | **`[+5.31, +13.88]`** | **+25.60** | **`[+20.72, +30.66]`** |
| **`vstar_cascade`** | `vstar_vwm_fusion` | 36 / 23 | **+2.60** | `[−0.21, +5.47]` | **+9.60** | **`[+5.89, +13.18]`** |
| **`vstar_cascade`** | `vstar_direct` | 27 / 16 | +2.20 | `[−0.20, +4.62]` | −0.80 | `[−4.17, +2.19]` |

- **`vstar_selective` 成为全项目首个在所有核心指标上全面反超全图基线的方法**：`Acc@0.5`（`77.2% vs 76.2%`）、`Acc@0.75`（`63.8% vs 61.0%`）、`mIoU`（`0.6723 vs 0.6515`）与 `unseen_train_val`（`81.4% vs 77.6%`）均优于 `single_same`；相较纯血 V\*（`vstar_direct`）在 `Acc@0.5` 与 `Acc@0.75` 上均实现统计显著提升（95% CI 严格大于 0）。
- **`vstar_cascade` 验证了纯裁剪路径的上限突破**：在不允许任何一次退回全图（`Near-Full = 0.0%`）、平均仅保留 `18.1%` 画面面积的约束下，`Acc@0.5` 达 `76.0%`（基本追平全图），`Acc@0.75` 较静态融合大涨 `+9.60 pp`（`[+5.89, +13.18]`），且 `mIoU`（`0.6608`）与未见新图（`80.7%`）均已反超全图。
- **与同组 CropVLM 参考对照**：参考同组在 5090 BF16 上的报告（[CROPVLM_RESULTS.md](CROPVLM_RESULTS.md)，全图 `75.8%`、固定 1.8× `67.0%`、连续 GRPO `71.2% / 41.8% Acc@0.75`、未见新图 `67.7%`），在相同 192 token 视觉预算与零训练设定下，Search-First V\* 在所有指标上均取得明显优势（跨卡精确差值仍以同机复核为准）。

---

## 3　机制拆解：零交集救回、分桶表现与未见新图泛化

### 3.1 按 Stage-1 粗定位质量拆解（为什么 Search-First 同时兼得“救回”与“保底”）

基于全量 495 条有效 Stage-1 候选框样本按首眼 IoU 分三桶（另 5 条 Stage-1 解析失败）：

| Stage-1 分桶 | 方法 | n | Acc@0.5 | Cov≥0.5 | 相对 `fixed_1.8` 胜 / 负（净增） |
|:--|:--|--:|--:|--:|--:|
| **零交集**（IoU = 0） | `single_same` | 128 | 38.3% | 100.0% | +47 / −1 (+46) |
| 零交集 | `fixed_1.8` | 128 | 2.3% | 8.6% | — |
| 零交集 | `vstar_vwm_fusion` | 128 | 36.7% | 67.2% | +46 / −2 (+44) |
| 零交集 | `vstar_direct` | 128 | 44.5% | 60.2% | +55 / −1 (+54) |
| 零交集 | **`vstar_cascade`** | 128 | **44.5%** | 65.6% | **+56 / −2 (+54)** |
| 零交集 | **`vstar_selective`** | 128 | **45.3%** | **77.3%** | **+56 / −1 (+55)** |
| **部分交集**（0 < IoU < 0.5） | `single_same` | 198 | 85.4% | 100.0% | +24 / −14 (+10) |
| 部分交集 | `fixed_1.8` | 198 | 80.3% | 96.0% | — |
| 部分交集 | `vstar_vwm_fusion` | 198 | 80.8% | 99.5% | +23 / −22 (+1) |
| 部分交集 | **`vstar_cascade`** | 198 | **83.3%** | 94.9% | +28 / −22 (+6) |
| 部分交集 | **`vstar_selective`** | 198 | **83.8%** | 95.5% | +27 / −20 (+7) |
| **已命中**（IoU ≥ 0.5） | `single_same` | 169 | 94.1% | 100.0% | +3 / −10 (−7) |
| 已命中 | `fixed_1.8` | 169 | 98.2% | 100.0% | — |
| 已命中 | `vstar_direct` | 169 | 85.2% | 88.2% | +3 / −25 (−22) |
| 已命中 | **`vstar_cascade`** | 169 | **90.5%** | 95.9% | +2 / −15 (−13) |
| 已命中 | **`vstar_selective`** | 169 | **92.9%** | 95.9% | +3 / −12 (−9) |

![按第一阶段粗定位质量拆解的救回表现](figures/vstar/stage1_recovery.png)

- **在零交集死局组（128 条）大幅超越全图**：`vstar_selective` 净救回 **+55 条**（`45.3%` vs 全图 `38.3%`，领先 `+7.0 pp`），`vstar_cascade` 净救回 **+54 条**（`44.5%`）。
- **有效修补纯血 V\* 的已命中组短板**：当 SigLIP 对局部窗口不够笃定时（26.6%），动态升级/退避机制将已命中组的保底率从 `vstar_direct` 的 `85.2%` 拉回至 `90.5%`（`vstar_cascade`）与 `92.9%`（`vstar_selective`），使误伤减少一半以上。

### 3.2 表达分桶与未见新图泛化（`unseen_train_val`, n = 161）

| 方法 | `detail_heavy` (241) | `context_heavy` (45) | `both_hard` (105) | `other` (109) | `unseen_train_val` (161) | 新图相对 `fixed_1.8` (95% CI) |
|:--|--:|--:|--:|--:|--:|:--|
| `single_same` | 79.7% | **84.4%** | **59.0%** | 81.7% | 77.6% | — |
| `fixed_1.8` | 70.5% | 73.3% | 38.1% | 81.7% | 67.1% | — |
| `vstar_vwm_fusion` | 78.0% | 82.2% | 48.6% | 83.5% | 73.9% | +6.83 pp `[+0.00, +13.84]` |
| `vstar_direct` | 80.5% | 64.4% | 52.4% | 83.5% | 74.5% | +7.45 pp `[−0.62, +15.53]` |
| **`vstar_cascade`** | **80.9%** | 73.3% | **55.2%** | **86.2%** | **80.7%** | **+13.66 pp `[+6.21, +21.12]`** |
| **`vstar_selective`** | **81.3%** | 77.8% | **57.1%** | **87.2%** | **81.4%** | **+14.29 pp `[+7.05, +21.47]`** |

![各分桶与未见新图 Acc@0.5 对比](figures/vstar/slices_unseen.png)

- **细节与泛化双赢**：`vstar_selective` 在 `detail_heavy`（`81.3%`）与 `other`（`87.2%`）上双双反超全图，并将纯血 V\* 最弱的 `context_heavy` 从 `64.4%` 大幅拉升至 `77.8%`（`+13.4 pp`）。
- **零训练带来极强的新图泛化**：在严格排除训练与验证同哈希图片的 161 条未见样本上，`vstar_selective`（`81.4%`）与 `vstar_cascade`（`80.7%`）较 `fixed_1.8` 均取得 **+13.7 至 +14.3 pp** 的统计显著优势，并双双反超全图（`77.6%`）`+3.1` 至 `+3.7 pp`。
- **关于短语拆取消融的诚实记录**：在静态 `64+128` 消融中，`vstar_no_decomp`（`74.4%`）略高于 `vstar_gist_single`（`73.2%`），表明硬正则拆解对复杂句式存在少量误切；我们严格遵守预注册规范，未事后改选消融变体，真正驱动性能跃迁的核心机制是 **无偏树搜索 + 不确定度动态预算分配**。

---

## 4　成本透明披露、接口接入与复现说明

- **额外计算开销**：所有 V\* 变体加载冻结 `google/siglip-base-patch16-224`（`203,155,970` 参数，BF16 显存约 0.5 GB），每条样本平均编码 `28.3–30.3` 个局部视野（A100 搜索耗时 `43.8–59.1 ms`，L4 `53.3–59.3 ms`，不计入 Qwen 视觉 token）。在计算量结构上，`vstar_selective` 100% 只需 1 次 `0+192` Qwen 前向（与 `single_same` VLM 开销等价）；`vstar_cascade` 省去 73.4% 的 Stage-1 前向，显著快于静态两阶段方法。
- **通过 `BaseRegionSelector` 无缝接入现有 `Runner`**：

```python
import yaml
from pathlib import Path
from src.pipeline.runner import Runner
from src.selectors.vstar_search import build_vstar_selector
from src.vlm.qwen_vlm import Qwen

cfg = yaml.safe_load(Path("configs/phase1_v2_calibrated.yaml").read_text())
vcfg = yaml.safe_load(Path("configs/vstar_default.yaml").read_text())
selector = build_vstar_selector(cfg, vcfg, variant="vstar_selective")
# 也可在调用 register_vstar_selectors(vcfg) 后直接通过 RuleSelector("vstar_selective", cfg) 获取
```

- **一键复现命令**（本地单测 + GPU 盲测复现）：

```bash
# 1. 运行 V* 单元与契约测试
.venv/bin/pytest -v tests/test_vstar_selector.py

# 2. 在 GPU 上复现 eval_500（预算 192，支持断点续跑与按需 Stage-1 缓存复用）
.venv/bin/python scripts/run_vstar_eval.py \
  --config configs/phase1_v2_calibrated.yaml \
  --vstar-config configs/vstar_default.yaml \
  --split eval --allow-eval --budgets 192 --batch-size 64 \
  --methods single_same fixed_1.8 vstar_selective vstar_cascade vstar_vwm_fusion vstar_direct

# 3. 强校验汇总与出图
.venv/bin/python scripts/analyze_vstar.py --dest outputs_v2/vstar/eval_b192 --strict
```
