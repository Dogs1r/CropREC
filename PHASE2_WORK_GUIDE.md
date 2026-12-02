# CropVLM 第二阶段开发与实验工作指南（嫁接 V\* 与 CropVLM）

> **目标读者**：接手 `/home/dogsir/Cropvlm` 工作区、负责第二阶段方法嫁接与核心对比实验的执行 AI。  
> **前置条件**：第一阶段基座及 v2 校准修复已完成（见 `configs/phase1_v2_calibrated.yaml`、`src/` 全部模块及 33/33 通过的 `tests/`）。  
> **阶段核心目标**：在**完全统一的冻结底座（`Qwen/Qwen3.5-4B`）、统一视觉 Token 预算审计口径、统一互斥数据划分（`train=1200 / val=250 / eval=500`）**下，将两类代表性前沿范式——**V\*（引导视觉搜索 + 视觉工作记忆）** 与 **CropVLM（冻结 VLM + 轻量学习裁剪器 + SFT/GRPO 强化学习）**——通过 `BaseRegionSelector` 接口无缝嫁接到当前基座，完成“显式规则 vs V\* 视觉搜索 vs CropVLM 轻量学习选择器”的严谨对照实验。

---

## 1. 第一阶段基座现状与必须遵守的硬性前提

在写任何第二阶段代码前，必须先阅读并确认以下现状（及最新 50 条 v2 实测结果）：

> **v2 校准基座 50 条冒烟实测结果（`outputs_v2/sanity_verification.json`，RTX 5080 BF16）**：
> * `single_low_64`（63.0 tokens）：`Acc@0.5 = 0.420`, `Acc@0.75 = 0.080`, `mIoU = 0.386`
> * `single_same_192`（192.0 tokens）：`Acc@0.5 = 0.720`, `Acc@0.75 = 0.500`, `mIoU = 0.617`
> * `single_native_300`（300.0 tokens，640×480 原生无损）：`Acc@0.5 = 0.840`, `Acc@0.75 = 0.660`, `mIoU = 0.723`
> * `fixed_1.8_192_local_only`（186.9 tokens）：`Acc@0.5 = 0.720`, `Acc@0.75 = 0.420`, `mIoU = 0.597`, `parse_fail = 0.000`
> * `fixed_1.8_192_local_and_global`（188.6 tokens）：`Acc@0.5 = 0.520`, `Acc@0.75 = 0.120`, `mIoU = 0.475`（较旧版 `0.040` 修复 13 倍，但在 192 紧预算下重复喂全图挤占局部仅剩 64 tokens）
> * **关键诊断**：Stage 1（`bg=64`）解析失败率降至 **`0.0%`**，Top-1 `Acc@0.5 = 0.440`（高于同预算单阶段 `0.420`），`reference_objects` 提取率由旧版 `8.8%` 跃升至 **`46.0%`**（23/50），`Recall@K(IoU≥0.3) = 0.720`。仅靠最简单的固定倍率裁剪即把 `0.440` 拉升至 `0.720`（追平 `single_same_192`）。建议在 Step 2.0 中同时做一次 `stage1_global_budget` 小消融（对比 `bg=64` 与 `bg=96`，如 `96+160=256`），确定最佳粗定位预算甜点！

1. **统一配置基准**：使用 **`configs/phase1_v2_calibrated.yaml`**（输出根目录为 `outputs_v2/`；严禁覆盖一阶段旧归档 `outputs/`）。
   * RoboRefIt 原图统一为 **`640 × 480`**，在 Qwen3.5（`patch_size=16, merge_size=2` → $32 \times 32$ 像素/token）下**全图无损原生分辨率 = `300` tokens**。
   * 已关闭全图人工超分（`allow_upscale_global: false`），主实验预算档位校准为受限区间 **`total_budgets: [128, 192, 256]`**（主对照档位 `192`，Stage 1 预算 `64`，原生全图参考上界 `300`）。
   * 数据划分已生成严格互斥的 4 份清单（均在 `outputs_v2/`）：
     * `test_train.json`（1,200 条）—— 仅用于第二阶段训练 CropVLM 选择器；
     * `test_val.json`（250 条）—— 仅用于超参调优、早停与模型选择；
     * `test_eval.json`（500 条）—— **最终盲测评测集，训练与调参阶段严禁触碰！**
     * `test_sanity.json`（50 条）—— 快速冒烟验证集。
   * *(可选加分)* 若后续补充了 VL-Grasp 官方 `train / testA / testB` 原始数据，可直接替换训练集并在 `testB`（跨场景分布外）上报告泛化性能。
2. **统一插拔接口**：
   * `Runner.run(..., selector=<BaseRegionSelector实例>)`（位于 `src/pipeline/runner.py`）已支持外部直接注入自定义选择器，`SelectorInput.extra` 中自动提供 `image_path`、`has_relation` 与 `stage1` 原始记录。
   * **禁止直接修改 `Runner` 的预算审计逻辑或绕过 `audit()`**；所有新方法必须通过继承 `src/selectors/base.py` 中的 `BaseRegionSelector` 接入，或在多轮调用主 VLM 时严格把**每一轮的真实视觉 Token 全部累加到 `visual_tokens_total`**。
3. **本机硬件约束**：
   * 单卡 **NVIDIA GeForce RTX 5080（16 GB VRAM）**。冻结的 `Qwen/Qwen3.5-4B` (BF16) 约占 **9.2 GB** 显存，留给外挂轻量模块（如 CLIP/SigLIP 特征提取器、轻量策略头）的可用显存约 **5–6 GB**，完全足够，但禁止再加载第二个大型 VLM（如 7B 搜索模型）。

---

## 2. 第一步：先补齐 v2 校准基座的完整基线（Step 2.0）

在嫁接新方法之前，先用 `configs/phase1_v2_calibrated.yaml` 跑完 `outputs_v2/` 的标准对照基线与显式规则，建立干净的统一跑分榜：
1. 确认 `outputs_v2/stage2_selection.json`（根据 50 条冒烟结果在 `local_only` 与 `local_and_global` 中选出最优 Stage 2 模式；注意 `local_and_global` 把局部裁剪图放图 1、全图放图 2，已规避旧版图 1 坐标偏移问题）。
2. 运行：
   ```bash
   .venv/bin/python scripts/02_run_baselines.py configs/phase1_v2_calibrated.yaml
   .venv/bin/python scripts/03_run_explicit_rules.py configs/phase1_v2_calibrated.yaml
   ```
3. 核查 `outputs_v2/eval/` 下的核心基线表，确认以下 3 组标尺均已就位：
   * `single_stage_low_res` (`64`), `single_stage_same_budget` (`128, 192, 256`), `single_stage_high_res` (`300` 原生全图)
   * 显式规则族：`fixed_1.2/1.8/2.5/3.5`, `candidate_union`, `relation_aware_heuristic`
   * Oracle 参考：`best_of_fixed_scales_oracle`, `oracle_gt_crop`

---

## 3. 嫁接方案一：V\*（Guided Visual Search + Visual Working Memory）

### 3.1 设计思想与嫁接原则
原版 **V\***（CVPR 2024）通过“语言引导的视觉搜索 + 视觉工作记忆（VWM）”在信息不足时定位高分局部区域。在我们的 16GB 单卡冻结 VLM 设定下，不能外挂笨重的第二套 7B 搜索大模型，因此实现一个忠实保留其核心机制、轻量且预算完全透明的 **`VStarLiteSelector`**（置于 `src/selectors/vstar_search.py`）。

### 3.2 模块组成与流程
1. **轻量引导打分器（Guided Scorer）**：
   * 使用冻结的轻量图文匹配模型（首选 **`google/siglip-base-patch16-224`** 或 **`openai/clip-vit-base-patch16`**，显存仅 ~0.4–0.6 GB；特征提取可缓存）。
   * 解析指代表达 $T$ 为目标短语与可选参照物短语（轻量规则提取或基于 Stage 1 返回的 `reference_objects` 标签）。
2. **不确定性触发门控（Search Trigger）**：
   * 若 Stage 1 已给出高置信度单一候选且无空间关系歧义（例如 `len(candidates) == 1`、`score >= 0.9`、`not has_relation` 且候选框面积适中），直接采用紧凑放大，避免无效搜索；
   * 若存在多候选、空间关系词、或目标面积极小/低置信度，则触发视觉搜索。
3. **两层粗到细启发式搜索（Best-First Guided Tree Search）**：
   * 将原图构造为 **2 层候选视野金字塔**（如 Level 1：$2 \times 2$ 重叠子窗口 + 以 Stage 1 候选/参照物为中心的候选窗口；Level 2：对 Level 1 得分最高的前 2 个区域再细分局部窗口）。
   * 用轻量图文打分器计算各子区域对**目标表达**与**参照上下文**的综合相关性分数（融合 Stage 1 粗框先验 IoU 加权，避免纯 CLIP 偏离空间关系）：
     $$S(R) = \alpha \cdot \text{Sim}_{\text{CLIP/SigLIP}}(R, T) + \beta \cdot \text{Prior}_{\text{Stage1}}(R) + \gamma \cdot \text{ContextBonus}(R, \text{refs})$$
   * 选出最优目标区域 $R_{\text{target}}$（以及可选的上下文/参照区域 $R_{\text{ctx}}$）。
4. **视觉工作记忆输出（VWM Interface）**：
   * **模式 V\*-Single（单融合局部视野）**：输出覆盖 $R_{\text{target}}$ 及必要上下文的单个最优 `CropProposal(bbox, budget_local)`，适配 `local_only` / `local_and_global`；
   * **模式 V\*-VWM（双视野工作记忆对照）**：若 `local_and_global` 在冒烟验证中稳定有效，直接以 `[R_target (高分局部), global_image (低分全局)]` 作为 VWM 输入 Stage 2，严格保证累计视觉 Token ≤ $B_{\text{total}}$。
5. **消融与透明披露**：
   * 必须在汇总报告中单独记录轻量引导打分器的**参数量、显存占用与单样本搜索耗时（ms）**，与纯几何显式规则公平区分。

---

## 4. 嫁接方案二：CropVLM（冻结 VLM + 轻量学习裁剪器 + SFT/GRPO）

### 4.1 设计思想与嫁接原则
原版 **CropVLM**（arXiv 2025 / CVPRW 2026）的核心在于：**冻结主 VLM，不依赖人工标注裁剪框，用冻结主 VLM 的下游表现作为奖励信号，通过 SFT 冷启动 + GRPO 强化学习训练一个轻量裁剪选择器**。

在我们的基座上分两步递进落地（置于 `src/selectors/cropvlm_selector.py` 与训练脚本 `scripts/05_train_cropvlm.py`），确保先稳拿可复现增益，再冲击更强的连续框优化：

### 4.2 统一输入状态特征 $s$（严禁泄露任何 GT 信息！）
每条样本仅使用推理期合法可得的信息构造紧凑状态向量 $s$：
1. **Stage 1 几何与不确定性特征（~24 维）**：
   * Top-1 粗框归一化坐标 $(x_1, y_1, x_2, y_2)$、中心点 $(c_x, c_y)$、宽 $w$、高 $h$、面积占比 `area_ratio`、长宽比 $\log(w/h)$；
   * 候选数量 `num_cands`、Top-1 置信度 `score_0`、Top-1 与 Top-2 的置信度差、Top-1 与 Top-2 中心距离及并集面积占比；
   * 参照物数量 `num_refs`、Top-1 与主参照物并集面积占比及中心距离；
   * `parse_failed` 标志、Stage 1 输入预算占比 $B_g / B_{\text{total}}$。
2. **语言特征（轻量冻结编码器）**：
   * 用冻结的轻量编码器（如 SigLIP/CLIP 文本编码器或 `sentence-transformers/all-MiniLM-L6-v2`，与 V\* 复用同一视觉-语言编码器更省显存！）提取表达向量，经线性层投影到低维（如 64 维），并拼接显式语言特征（表达词数、`has_relation`、`has_detail_attr`）。
3. **可选视觉上下文特征（消融项）**：
   * 提取原图与各候选局部裁剪区域的冻结 SigLIP/CLIP 视觉嵌入，计算“候选裁剪 vs 全图”的余弦相似度与图文匹配分（对每个候选动作提供视觉质量感知）。

### 4.3 方案二 A：离散动作 CropVLM（`CropVLMDiscreteSelector` —— 必做，稳健基石）
1. **动作空间 $\mathcal{A}$（6 个互补的区域生成动作）**：
   * `a0`: `fixed_1.2`（极限保细节）
   * `a1`: `fixed_1.8`（中等偏紧）
   * `a2`: `fixed_2.5`（均衡细节与周边）
   * `a3`: `fixed_3.5`（大范围上下文）
   * `a4`: `candidate_union`（多候选消歧并集）
   * `a5`: `target_plus_ref_union`（Top-1 + 参照物并集，无参照物时回退 `fixed_2.2`）
2. **离线 Oracle Reward 缓存构建（仅在 `test_train.json` [1200] 与 `test_val.json` [250] 上运行！）**：
   * 先缓存 `train + val` 的 Stage 1 粗定位（`outputs_v2/cache/stage1_trainval_bg{bg}.jsonl`）。
   * 对每条训练/验证样本，依次用 6 个动作生成局部裁剪并调用冻结 `Qwen/Qwen3.5-4B` 完成 Stage 2 推理，记录每个动作 $a \in \mathcal{A}$ 的真实下游奖励：
     $$r(s, a) = \text{IoU}(\hat{b}_a, b_{\text{gt}}) + 0.5 \cdot \mathbb{I}[\text{IoU}(\hat{b}_a, b_{\text{gt}}) \ge 0.5] + 0.25 \cdot \mathbb{I}[\text{IoU}(\hat{b}_a, b_{\text{gt}}) \ge 0.75]$$
   * 落盘至 `outputs_v2/cropvlm_cache/offline_rewards_train.jsonl` 与 `offline_rewards_val.jsonl`（**一次性离线构建，后续训练与消融实验均在秒级完成！**）。
   * *(效率提示)* 若 1200×6 推理耗时偏长，可先用前 600 条跑通全流程验证收益，再补齐全部 1200 条。
3. **两阶段训练（忠实对标 CropVLM：SFT → GRPO）**：
   * **网络结构**：轻量 MLP / Cross-Attention 策略网络 $\pi_\theta(a \mid s)$（参数量 < 1M，推理耗时 < 2 ms，Dropout=0.2 + Weight Decay 防小样本过拟合）。
   * **阶段 1（SFT 冷启动）**：用每个样本的软奖励分布 $\text{softmax}(r(s, \cdot) / \tau)$ 或最优动作标签做 Cross-Entropy / KL 蒸馏训练，在 `val` 上选最佳检查点。
   * **阶段 2（GRPO 策略优化）**：对每个样本 $s$ 的完整动作组 $\{a_1, \dots, a_6\}$ 计算组内相对优势：
     $$\hat{A}_i = \frac{r(s, a_i) - \text{mean}_j\, r(s, a_j)}{\text{std}_j\, r(s, a_j) + \epsilon}$$
     使用带 KL 正则（锚定 SFT 参考策略 $\pi_{\text{ref}}$）的 GRPO 目标最大化期望优势：
     $$\mathcal{L}_{\text{GRPO}}(\theta) = -\mathbb{E}_{s} \sum_{i} \frac{\pi_\theta(a_i \mid s)}{\pi_{\text{old}}(a_i \mid s)} \hat{A}_i + \beta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$$
   * **消融必须保留**：同时评测 **`cropvlm_discrete_sft`** 与 **`cropvlm_discrete_grpo`**，以及特征消融（仅几何 vs 几何+文本 vs 几何+文本+视觉）。

### 4.4 方案二 B：连续裁剪框残差 CropVLM（`CropVLMContinuousSelector` —— 进阶亮点）
* 在方案二 A 跑通并验证有效后实现：
  * 策略网络输出 4 维连续高斯分布 $\mathcal{N}(\mu_\theta(s), \sigma^2)$，对应以 Top-1 粗框为基准的**四边非对称扩张倍率** $(\alpha_{\text{left}}, \alpha_{\text{right}}, \alpha_{\text{top}}, \alpha_{\text{bottom}}) \in [0.0, 2.0]^4$（相比对称固定倍率，能专门朝参照物所在一侧扩展而不浪费另一侧像素！）。
  * **SFT 冷启动**：回归离线 Reward 最高动作对应的等效四边扩张量；
  * **在线/半在线 GRPO 微调**：对训练集中的困难子集（如 Stage 1 有偏差或含空间关系的样本），每次采样 $G=4$ 个连续裁剪框，实时调用冻结 `Qwen/Qwen3.5-4B` 计算真实 Stage 2 IoU 奖励并做 GRPO 策略梯度更新（全程只更新 < 1M 参数的策略网络，冻结主 VLM 显存零额外增长）。

---

## 5. 第二阶段新增目录结构与脚本约定

```text
src/
├── features/
│   └── lightweight_encoder.py     # 冻结 SigLIP/CLIP 图文编码器封装与离线特征缓存
└── selectors/
    ├── vstar_search.py            # VStarLiteSelector（引导搜索 + VWM）
    └── cropvlm_selector.py        # CropVLMDiscreteSelector & CropVLMContinuousSelector

scripts/
├── 05_build_cropvlm_rewards.py    # 在 train/val 上离线生成动作 Reward 表（支持断点续跑）
├── 06_train_cropvlm.py            # 训练 SFT / GRPO（离散 & 连续）选择器并在 val 上选优
├── 07_eval_phase2_methods.py      # 在盲测 eval_500 上统一评测 V*、CropVLM 及多预算曲线
└── 08_summarize_phase2.py         # 生成总对比表、Oracle 红利吸收率、分桶曲线与消融报告

configs/
└── phase2_default.yaml            # 继承 v2 校准预算口径，补充 V* 与 CropVLM 超参
```

---

## 6. 分步执行计划与验收标准（Definition of Done）

请严格按以下顺序推进，每步达标后再进入下一步：

1. **Step 2.0（v2 基座全量基线补齐）**：用 `configs/phase1_v2_calibrated.yaml` 跑完 `outputs_v2/` 下全部单阶段基线与显式规则，确认紧预算（`128 / 192 / 256`）下的数据完整无缺失。
2. **Step 2.1（嫁接并评测 V\*）**：实现 `VStarLiteSelector` + 单元测试（验证预算守恒、坐标合法、不读 GT），先在 50 条冒烟集跑通，再在 `eval_500` 的主预算 `192`（及 `128 / 256`）上完成评测。
3. **Step 2.2（构建离线 Reward 并训练离散 CropVLM）**：在严格互斥的 `train=1200` / `val=250` 上构建离线 Reward 缓存，训练并对比 `cropvlm_discrete_sft` 与 `cropvlm_discrete_grpo`，同时完成特征消融（Geom vs Geom+Text vs Geom+Text+Vision）。
4. **Step 2.3（进阶：连续框 CropVLM）**：实现非对称四边扩张的 `CropVLMContinuousSelector`（SFT + GRPO），在 `val` 上选优后于 `eval_500` 评测。
5. **Step 2.4（最终统一横评与报告 `outputs_v2/PHASE2_REPORT.md`）**：
   * 输出四大阵营（单阶段基线 / 显式规则 / V\* / CropVLM / Oracle）在 **整体与 `detail_heavy / context_heavy / both_hard` 分桶** 上的完整对比表；
   * 计算核心衡量指标：
     1. 相对 `single_stage_same_budget` 的 $\Delta \text{Acc@0.5}$ 与 $\Delta \text{Acc@0.75}$；
     2. 相对最优单一固定倍率的提升，以及**吸收 `Best-of-Actions Oracle` 潜力空间的比例**；
     3. 各方法的**真实平均视觉 Token、额外模块参数量与端到端延迟**；
   * 绘制 3 张核心汇报图：
     * `phase2_budget_vs_acc.png`（四大阵营跨预算 `128/192/256/300` 曲线）；
     * `phase2_slice_comparison.png`（Detail vs Context vs Both 分桶柱状对比图）；
     * `phase2_action_distribution.png`（CropVLM 在 Detail 桶与 Context 桶上学会选择的动作/倍率分布对比——**直观证明模型真的学会了“细节用紧裁、关系用扩裁”！**）。

### 严格禁止事项（红线）
* **严禁数据泄露**：`test_eval.json`（500 条）绝不能出现在任何 SFT、GRPO、超参筛选或阈值调优中。
* **严禁漏算视觉预算**：任何调用主 VLM 的中间步骤均须计入 `visual_tokens_total`；外挂 SigLIP/CLIP 等轻量网络的参数量与延迟必须显式汇报。
* **严禁修改冻结 VLM 权重**：`Qwen/Qwen3.5-4B` 全程保持 `eval()` 与 `requires_grad_(False)`。
