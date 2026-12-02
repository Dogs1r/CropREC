# CropVLM 第一阶段开发与实验工作指南（AI 执行规格书）

> **目标读者**：接手 `/home/dogsir/Cropvlm` 工作区的开发与实验执行 AI。  
> **任务范围**：完成课题 **《Where to Look Closer: Balancing Detail and Context for Referring Expression Comprehension》** 的 **第一阶段全部工程落地与实验验证**，包括：
> 1. 搭建可复用、模块化的两阶段冻结 VLM 底座框架；
> 2. 跑通 RoboRefIt 数据加载、分桶标注、精确视觉 Token 预算审计与统一评测体系；
> 3. 完成核心 Baseline 对比实验；
> 4. 实现并评测第一批简易/显式裁剪策略模块，验证“目标细节 vs 空间上下文”的权衡现象；
> 5. 为第二阶段（轻量学习选择器）预留标准接口并落盘逐样本结构化日志。

---

## 1. 项目核心科学问题与硬性约束

### 1.1 任务设定
* **任务**：指代表达理解（Referring Expression Comprehension, REC）——输入一张室内 RGB 图像 $I$ 与一段自然语言指代表达 $T$，输出目标物体的二维边界框 $\hat{b} = [x_1, y_1, x_2, y_2]$（原图像素坐标）。
* **核心设定**：
  1. **VLM 全程冻结**：禁止对 VLM 进行任何微调或参数更新。
  2. **严格控制总视觉输入预算（$B_{\text{total}}$）**：所有对比方法必须在**相同的总视觉 Token 预算**口径下比较。
  3. **核心研究假设**：给定 Stage 1 从低分辨率全图得到的粗定位结果，局部裁剪存在 **目标细节分辨率（Detail）** 与 **消歧所需参照上下文（Context）** 之间的权衡（紧裁保细节但可能裁掉参照物；扩裁保上下文但在同预算下降低目标有效分辨率）。

### 1.2 硬性工程约束（红线，不可违反）
1. **视觉预算必须真实审计**：不得仅靠肉眼估计缩放尺寸。每次调用 VLM 前，必须从 `processor` 的实际输出（`image_grid_thw` 或 `<|image_pad|>` token 计数）记录**真实消耗的视觉 Token 数**，并写入逐样本结果日志。
2. **总预算计算口径必须透明且统一**：
   * 主口径采用 **两阶段累计视觉 Token 总和**：
     $$B_{\text{total}} = B_{\text{global}}^{\text{stage1}} + B_{\text{stage2}}$$
     其中：
     * 若 Stage 2 **仅输入局部裁剪图**（`local_only` 模式），则 $B_{\text{stage2}} = \sum_i B_{\text{local}, i}$；
     * 若 Stage 2 **同时输入低分全图与局部裁剪图**（`global_and_local` 模式且未跨轮复用 KV Cache），则 $B_{\text{stage2}} = B_{\text{global}}^{\text{stage2}} + \sum_i B_{\text{local}, i}$。
   * 单阶段同预算公平基线（`single_stage_same_budget`）必须直接使用同等大小的 $B_{\text{total}}$ 作为单张全图预算。
3. **本机硬件限制**：当前环境为单卡 **NVIDIA GeForce RTX 5080（16 GB VRAM）**，Python 3.12。
   * 主力模型采用 **`Qwen/Qwen3.5-4B`**（BF16 全精度，显存约 10–12 GB；若遇到 `transformers` 兼容性问题且短期无法解决，允许按配置切换至 `Qwen/Qwen3-VL-4B-Instruct`，但必须先验证并记录原因）。
   * 全程在 `torch.inference_mode()` 下运行，默认设置 `enable_thinking=False`（关闭思维链以保证速度与 JSON 格式稳定）。
4. **实验完全可复现与可延续**：固定随机种子（`seed=42`），每组实验必须输出**逐样本 JSONL 预测日志**（含 Stage 1 粗定位、选择器输出的裁剪框、实际 token 消耗、Stage 2 预测框、IoU），以便第二阶段直接复用或构建轻量学习选择器的离线 Oracle 监督数据。

---

## 2. 推荐项目目录结构

请在 `/home/dogsir/Cropvlm` 下按以下结构组织代码（配置文件模板已预先创建在 `configs/phase1_default.yaml`，请直接参考并按需扩展）：

```text
/home/dogsir/Cropvlm/
├── MODEL_AND_VRAM_ANALYSIS.md      # [已交付] 模型调研与显存评估
├── PHASE1_WORK_GUIDE.md            # [本文件] 第一阶段执行指南
├── configs/
│   └── phase1_default.yaml         # [已交付] 第一阶段默认配置
├── requirements.txt                # 依赖清单（需记录实测可用版本）
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── roborefit.py            # RoboRefIt 数据加载、格式标准化与坐标自检
│   │   └── slicing.py              # 自动将测试集划分为 Detail / Context / Both 子集
│   ├── vlm/
│   │   ├── base.py                 # 抽象 VLM 包装器接口
│   │   ├── qwen_vlm.py             # Qwen3.5 / Qwen3-VL 推理封装、精确 Token 控预算与审计
│   │   └── prompts.py              # Stage 1 / Stage 2 Prompt 模板与鲁棒 JSON/BBox 解析器
│   ├── selectors/
│   │   ├── base.py                 # ★ 统一 RegionSelector 抽象基类（为第二阶段学习选择器预留）
│   │   ├── explicit_rules.py       # 显式裁剪规则族（固定倍率、候选并集、关系启发式、多框分预算）
│   │   └── oracle.py               # GT-Guided Oracle 选择器（用于测算理论上限）
│   ├── pipeline/
│   │   ├── runner.py               # 单阶段与两阶段统一推理流水线（含坐标仿射反变换）
│   │   └── geometry.py             # BBox 变换、裁剪安全保护、IoU、覆盖率、有效分辨率计算
│   └── eval/
│       ├── metrics.py              # Acc@0.5, Acc@0.75, mIoU, 分桶指标, 误差归因统计
│       └── visualize.py            # 可视化对比图（原图+GT+粗框+裁剪框+最终预测框）
├── scripts/
│   ├── 00_check_env_and_data.py    # Step 0: 检查 GPU/PyTorch/模型加载 + RoboRefIt 坐标可视核验
│   ├── 01_sanity_check_50.py       # Step 1: 50 条样本冒烟测试 + Stage 2 两种模式对照
│   ├── 02_run_baselines.py         # Step 2: 跑全量/标准验证集 Baseline（下界/同预算/上界）
│   ├── 03_run_explicit_rules.py    # Step 3: 跑显式规则横评与多预算档位实验
│   └── 04_summarize_phase1.py      # Step 4: 生成第一阶段实验汇总 Markdown 报告与核心曲线图
├── data/                           # 本地缓存的数据集与划分索引（不提交大文件）
├── outputs/                        # 所有实验输出（按实验名分目录，含 jsonl、summary.json、可视化图）
└── tests/                          # 单元测试（重点测坐标变换、裁剪越界、预算换算、IoU 计算）
```

---

## 3. 核心模块详细设计规格

### 3.1 数据加载与坐标核验（`src/data/roborefit.py` & `slicing.py`）

1. **数据源获取**：
   * 第一阶段使用 Hugging Face `IffYuan/Roborefit` 的公开 `test`（2,000 条，字段为 `question_id`、`image`、`question`、`bbox`）。所有样本索引、日志和报告沿用 `test` 名称；公开元数据未说明与官方划分的对应关系。本阶段读取固定版本的 Hugging Face parquet 分片，可使用已下载的本地副本。
   * 统一抽象为标准样本结构 `Sample`：
     ```python
     @dataclass
     class Sample:
         sample_id: str
         split: str
         image_path: str            # 或内存 PIL.Image 缓存路径
         width: int
         height: int
         expression: str            # 指代表达文本
         gt_bbox: list[float]       # 严格统一为原图像素坐标 [x1, y1, x2, y2]
         meta: dict                 # 保留原始字段及分桶标签
     ```
公开 `test` 使用原图像素 xyxy 坐标。7 条标注越界 1 像素，保留样本，把越界分量截到图像边缘，日志记录原框、修正框和修正标记。默认用种子 42 分层抽取 500 条标准集，另从余下样本中抽取 50 条冒烟集。

2. **⚠️ 强制坐标格式自检（极易踩坑！）**：
   * RoboRefIt 不同来源的标注可能为 `[ymin, xmin, ymax, xmax]`、`[xmin, ymin, xmax, ymax]` 或 `[x, y, w, h]`。
   * **必须**在 `00_check_env_and_data.py` 中随机抽取 10 张图，将解析后的 `gt_bbox` 画在原图上并连同 `expression` 保存到 `outputs/data_check/`，通过检查框尺寸合理性（`x2 > x1`, `y2 > y1`, `0 <= x1 < x2 <= W`, `0 <= y1 < y2 <= H`）和人工/视觉复核确认坐标顺序 100% 正确后，方可进入下一步！
3. **测试集规模与子集切片（`src/data/slicing.py`）**：
   * 如果原始测试集过大（如数千条导致单卡多组实验耗时过长），在第一阶段可先构造一份固定种子的 **标准评测子集**（例如 `eval_subset_500.json`，固定 500 条分层采样样本，覆盖小/中/大目标及关系表达），并在配置中支持一键切换至全量测试集（即完整公开 `test`，2,000 条）。
   * 自动为每条样本打上 **机理分桶标签**，写入 `meta["slice"]`：
     * `area_ratio = ((x2 - x1) * (y2 - y1)) / (W * H)`
     * `is_small`: `area_ratio < 0.025`（具体阈值可按数据集分位数如 bottom 30% 自动校准并记录）
     * `has_relation`: 基于规则词典检测空间/参照关系词（如 `left, right, top, bottom, front, behind, back, next to, beside, near, between, above, below, closer, farthest, middle, center, second, third, near the, on the` 等）
     * `has_detail_attr`: 检测细粒度属性词（颜色、材质、文字、形状、图案等）
     * 生成核心评估分桶：`detail_heavy`（小目标且无明显空间关系，或依赖细粒度属性）、`context_heavy`（含明确空间关系词）、`both_hard`（同时小目标且含空间关系）、`other`。

---

### 3.2 冻结 VLM 封装与精确视觉预算控制（`src/vlm/qwen_vlm.py`）

1. **动态获取 Patch-Merge 像素因子**：
   * 不要硬编码 `28*28` 或 `32*32`！加载 `processor` 后动态读取：
     ```python
     patch_size = getattr(processor.image_processor, "patch_size", 16)
     merge_size = getattr(processor.image_processor, "merge_size", 2)
     factor = patch_size * merge_size  # Qwen3.5 / Qwen3-VL 为 32；Qwen2.5-VL 为 28
     pixels_per_token = factor * factor  # 1024 或 784
     ```
2. **按目标视觉 Token 预算缩放单张图像**：
   * 给定单张图目标预算 $B$（visual tokens），设置：
     * `max_pixels = B * pixels_per_token`
     * `min_pixels = max(16, int(0.5 * B)) * pixels_per_token`（注意：对于局部小裁剪图，若原裁剪区域本身像素面积小于 `max_pixels`，要明确区分“是否允许上采样至预算上限”，建议在配置中显式设置 `allow_upscale_crop: true/false`——默认允许在合理上限内通过 `min_pixels`/`max_pixels` 充分利用分配的预算，同时记录裁剪区域**原始有效像素**与**实际消耗 Token**）。
   * 在多图输入（如 Stage 2 同时输入全图 + 局部图）时，**必须支持为每张图独立指定 `min_pixels` 和 `max_pixels`**（可通过预先按 `smart_resize` 对各图分别缩放到对应 `factor` 倍数尺寸，再喂给 processor 并设足够宽松的全局上限，从而实现逐图独立预算控制！）。
3. **真实视觉 Token 审计（Audit）**：
   * 每次前向构造 `inputs = processor(...)` 后，必须统计真实视觉 token 数：
     * 优先从 `inputs["image_grid_thw"]` 计算：对第 $k$ 张图，$\text{tokens}_k = \frac{t_k \cdot h_k \cdot w_k}{\text{merge\_size}^2}$；
     * 并与 `inputs["input_ids"]` 中 `image_token_id` 的出现次数交叉校验，确保二者一致。
   * 返回 `VLMOutput(raw_text, parsed_boxes, visual_tokens_per_image, total_visual_tokens, latency_ms)`。

---

### 3.3 Prompt 设计与鲁棒解析（`src/vlm/prompts.py`）

1. **坐标约定**：
   * 明确在 Prompt 中规定 Qwen3.5/Qwen3-VL 原生最熟悉的格式：**`[x1, y1, x2, y2]`，整数归一化到 `[0, 1000]`**。
   * 映射回对应输入图像（原图或局部裁剪图）的像素坐标：
     $$x_{\text{px}} = \frac{x_{\text{norm}}}{1000.0} \times W_{\text{in}}, \quad y_{\text{px}} = \frac{y_{\text{norm}}}{1000.0} \times H_{\text{in}}$$
   * **注意验证**：在 `01_sanity_check_50.py` 中检查模型输出是否确实在 `[0, 1000]` 范围（如发现模型输出绝对像素坐标，解析器应有清晰检测和日志报警，并修正 prompt）。
2. **三类标准 Prompt**：
   * **Single-Stage Prompt（单阶段直接定位）**：要求严格返回 JSON `{"bbox_2d": [x1, y1, x2, y2]}`。
   * **Stage 1 Coarse Prompt（粗定位多候选 + 参照物）**：要求在低分全图上返回最多 3 个按置信度降序排列的候选目标框，以及消除歧义所需的参照物框（如有）：
     ```json
     {
       "candidates": [
         {"bbox_2d": [x1, y1, x2, y2], "score": 0.85, "reason": "brief note"}
       ],
       "reference_objects": [
         {"bbox_2d": [x1, y1, x2, y2], "label": "reference object name"}
       ]
     }
     ```
   * **Stage 2 Fine Prompt（细定位）**：
     * **模式 A（`local_only`，推荐优先测试）**：仅输入裁剪后的局部高分图，要求输出目标在该局部图中的 `{"bbox_2d": [x1, y1, x2, y2]}`，再由程序用确定性仿射变换映射回原图坐标系。
     * **模式 B（`global_and_local`，对照测试）**：输入两张图——图 1 为低分全图（可选在全图上绘制红色虚线框标注裁剪区域作为视觉锚点），图 2 为对应的局部高分放大图；明确指示模型“参考图 1 的全局空间关系，并在**图 2（局部放大图）的坐标系内**输出目标的 `bbox_2d`”，再映射回原图坐标系。
     * **为什么先在 50 条样本上对比模式 A 和模式 B？** VLM 在双图输入时容易发生“把图 1 的坐标当成图 2 的坐标输出”的坐标系混淆。必须先通过 `01_sanity_check_50.py` 实测确认哪种模式更稳、不漂移，并记录在报告中！
3. **鲁棒解析与降级策略**：
   * 用正则提取 JSON 代码块或首组合法 4 元坐标；若 Stage 1 返回空或格式非法，记录 `parse_failed=True` 并降级为全图框 `[0, 0, W, H]`（不能让整批实验崩溃，但必须统计解析失败率 `parse_fail_rate`）。

---

### 3.4 统一区域选择器接口与显式策略模块（`src/selectors/`）

#### 核心抽象接口（`src/selectors/base.py`）
为确保第二阶段的“轻量学习选择器”能零改动接入，必须严格遵守以下接口契约：

```python
@dataclass
class CropProposal:
    bbox: list[float]          # 原图像素坐标系下的裁剪框 [x1, y1, x2, y2]
    token_budget: int          # 分配给该裁剪框的视觉 token 预算
    tag: str = "local"         # 例如 "tight", "expanded_2.0x", "union", "context"

@dataclass
class SelectorInput:
    sample_id: str
    image_size: tuple[int, int]          # (W, H)
    expression: str
    candidates: list[dict]               # Stage 1 输出的候选框列表（已转为原图像素坐标）
    reference_objects: list[dict]        # Stage 1 输出的参照物框列表（原图像素坐标）
    budget_local: int                    # 可供分配的局部视觉 token 总预算
    extra: dict | None = None            # 预留字段：第二阶段可传图像路径/轻量特征/VLM隐状态

class BaseRegionSelector(ABC):
    name: str
    @abstractmethod
    def select(self, inp: SelectorInput) -> list[CropProposal]:
        """返回一个或多个裁剪提案，必须保证 sum(p.token_budget) <= inp.budget_local"""
        ...
```

#### 第一阶段需实现的策略模块（`src/selectors/explicit_rules.py` & `oracle.py`）
所有裁剪框生成后必须经过 `geometry.sanitize_crop_box()` 做安全处理：**裁剪边界截断到 `[0, W] x [0, H]`、设置最小边长保护（如 ≥ 64px）防止极端细小/扁平框畸变**。

1. **`FixedScaleSelector(scale)`**：
   * 以 Stage 1 Top-1 候选框为中心，宽高按倍率 `scale` 扩张（固定跑 4 档：`1.2`, `1.8`, `2.5`, `3.5`）。
   * **科学作用**：直接绘制“裁剪倍率 vs Detail/Context 子集精度”的权衡曲线，验证 Proposal 的核心假设。
2. **`CandidateUnionSelector(top_k=3, margin=1.2)`**：
   * 计算 Stage 1 前 `top_k` 个候选框的最小外接并集框，再外扩 `margin`（如 `1.2x`）。若只有 1 个候选框，退化为 `FixedScaleSelector(1.8)`。
   * **科学作用**：自动把容易混淆的多个同类物体同时包进局部高分视野。
3. **`RelationAwareHeuristicSelector`**：
   * 启发式自适应强规则：
     * 若 `reference_objects` 非空且表达包含空间关系词：取 Top-1 候选框与关键参照物框的并集框（外扩 `1.15x`），但若并集面积超过全图 `75%` 则适度回退以防细节严重稀释；
     * 若表达包含空间关系词或存在多个邻近候选框（但无显式参照物）：使用较大倍率（如 `2.5x` 或候选并集）；
     * 否则（纯外观/属性指代）：使用紧凑倍率（如 `1.3x`）最大化目标有效分辨率。
4. **`MultiCropSplitSelector(tight_scale=1.3, context_scale=2.8, split_ratio=0.6)`（可选对照）**：
   * 将局部预算 `budget_local` 一分为二：60% 预算给 Top-1 紧裁剪（看细节），40% 预算给大范围上下文裁剪（看关系），同时送入 Stage 2。
5. **`GTGuidedOracleSelector(scale=1.5)`（`oracle.py`，仅用于评测理论上限！）**：
   * 使用真实 `gt_bbox` 扩张 `scale` 倍（或从候选倍率中事后取最优 IoU，即 `BestOfFixedScalesOracle`），严格标注为 **Upper Bound / Oracle**，绝不作为正常方法参与排名，仅用于衡量“如果选择器完美决策，还能涨多少分”。

---

### 3.5 评测指标与诊断分析（`src/eval/metrics.py`）

每次实验结束后，必须自动计算并输出以下全套指标（总体 + 各分桶 `detail_heavy` / `context_heavy` / `both_hard`）：

1. **任务精度指标**：
   * `Acc@0.5`（IoU ≥ 0.5 比例，主指标）
   * `Acc@0.75`（IoU ≥ 0.75 比例，细节与边界精修敏感指标）
   * `mIoU`（平均 IoU）
2. **预算与效率指标**：
   * `avg_visual_tokens_stage1`、`avg_visual_tokens_stage2`、`avg_visual_tokens_total`（真实审计值）
   * `avg_latency_ms`、`parse_fail_rate`
3. **机理与误差归因指标**（必须实现！）：
   * `stage1_top1_acc05` / `stage1_recall_at_k`（Stage 1 粗定位 Top-K 至少有一个 IoU ≥ 0.3 或 0.5 的比例）
   * `crop_target_coverage`：裁剪框对真实目标 `gt_bbox` 的覆盖率 $\frac{\text{Area}(R \cap b_{\text{gt}})}{\text{Area}(b_{\text{gt}})}$ 的平均值与完全覆盖率（coverage ≥ 0.95 的比例）
   * `effective_target_tokens`：真实目标在局部输入图上实际分得的等效视觉 Token 数估算值 $\approx \frac{\text{Area}(R \cap b_{\text{gt}})}{\text{Area}(R)} \times B_{\text{local}}$（直观量化“细节清晰度”！）
   * **净增益对比**：自动计算相对 `single_stage_same_budget` 的 $\Delta \text{Acc@0.5}$ 和 $\Delta \text{Acc@0.75}$。

---

## 4. 分步执行计划与验收标准（请严格按顺序推进）

### Step 0：环境准备与数据自检（`scripts/00_check_env_and_data.py`）
* **操作**：
  1. 检查 CUDA / PyTorch / `transformers` / `accelerate` / `datasets` / `Pillow` / `matplotlib` 是否齐备，必要时安装并固化 `requirements.txt`（建议使用虚拟环境 `.venv` 隔离）。
  2. 验证 `Qwen/Qwen3.5-4B` 能成功加载到 RTX 5080（BF16），打印显存占用峰值、`patch_size`、`merge_size` 与一次单图推理耗时。
  3. 加载 RoboRefIt 数据，打印数据集划分规模、样本示例，并导出 10 张带 GT 框和文本表达的检查图到 `outputs/data_check/`。
* **验收标准**：无 OOM、无报错、视觉 token 审计数与 `image_grid_thw` 完全一致、10 张检查图的 GT 框与图像内容严丝合缝。

### Step 1：50 条样本冒烟测试与 Stage 2 范式选定（`scripts/01_sanity_check_50.py`）
* **操作**：
  1. 抽取 50 条分层样本（涵盖小目标与空间关系样本）。
  2. 快速测试：
     * `single_stage_low_res`（$B = 128$ tokens）
     * `single_stage_high_res`（$B = 1024$ tokens）
     * `two_stage_local_only`（$B_g = 128, B_l = 384$，固定 $1.8\times$ 裁剪）
     * `two_stage_global_and_local`（$B_g = 128$，Stage 2 传入低分全图 + 局部图，注意对齐总预算）
  3. 验证：
     * **前提验证**：低分全图与高分全图之间是否存在可观的精度差？
     * **坐标对齐验证**：对比 `local_only` 与 `global_and_local` 是否存在坐标系混淆，选定稳定、表现更好的默认 Stage 2 模式（另一个保留为可配置消融项）。
     * **单元测试**：运行 `pytest tests/`，确保坐标反变换、裁剪保护、IoU、Token 审计 100% 通过。
* **验收标准**：`parse_fail_rate < 5%`，坐标反变换经单元测试验证无误差，明确记录选定的 Stage 2 模式及原因。

### Step 2：标准评测集全套 Baseline 测试（`scripts/02_run_baselines.py`）
* **操作**：在标准评测集（如 500 条固定分层子集，若单次耗时允许可直接跑完整公开 `test`）上运行以下 4 组锚点实验：
  1. `single_stage_low_res`：$B_{\text{total}} = 128$ tokens（对应 Stage 1 单独表现，下界 1）
  2. `single_stage_same_budget`：**核心公平基线**，分别在 $B_{\text{total}} \in \{256, 512, 768\}$ tokens 下跑单阶段全图定位
  3. `single_stage_high_res`：$B_{\text{total}} = 1280$（或原图不降采样上限，上界 1）
  4. `oracle_gt_crop`：用 GT 框引导裁剪（$B_{\text{total}} = 512$，$B_g=128, B_l=384$，上界 2）
* **缓存优化**：Stage 1 在 $B_g = 128$（以及可选 $B_g = 192$）下的粗定位结果对后续所有裁剪策略都是**完全共享的**！务必将 Stage 1 粗定位输出缓存到 `outputs/cache/stage1_bg{B_g}.jsonl`，后续对比 6~7 种裁剪策略时直接复用缓存，可节省近一半推理时间且保证所有策略面对完全一致的粗定位输入！

### Step 3：简易/显式策略模块横评与权衡曲线实验（`scripts/03_run_explicit_rules.py`）
* **操作**：
  1. **主预算档位横评（$B_{\text{total}} = 512$，默认分配 $B_g = 128, B_l = 384$）**：
     * `FixedScaleSelector`：$s \in \{1.2, 1.8, 2.5, 3.5\}$
     * `CandidateUnionSelector`（Top-3 并集 + 1.2x margin）
     * `RelationAwareHeuristicSelector`
     * `MultiCropSplitSelector`（紧框 60% + 上下文框 40%）
     * 同时记录事后 `BestOfFixedScalesOracle`（每条样本从 4 个固定倍率中选最好结果，直接揭示“如果第二阶段学习选择器能选对倍率，理论上限有多高！”——这是立项进入第二阶段最有力的证据！）。
  2. **多预算档位对比**：挑出表现最好的 2 个显式规则（例如最优固定倍率 + `RelationAwareHeuristicSelector`），在 $B_{\text{total}} \in \{256, 512, 768\}$ 三档预算下与 `single_stage_same_budget` 对比，生成预算-精度曲线。
  3. **预算分配比例小消融（选做）**：在 $B_{\text{total}} = 512$ 下测试 $(B_g, B_l) \in \{(128, 384), (192, 320), (256, 256)\}$。

### Step 4：结果汇总、可视化与阶段交付（`scripts/04_summarize_phase1.py`）
* **操作**：自动读取 `outputs/` 下所有实验的 `summary.json` 与 `predictions.jsonl`，生成：
  1. **`outputs/PHASE1_REPORT.md`**：包含完整对比总表、分桶（Detail vs Context）对比表、误差归因表、`BestOfFixedScalesOracle` 潜力分析、关键发现与面向第二阶段的建议；
  2. **核心图表（`outputs/figures/`）**：
     * `tradeoff_scale_vs_slice.png`：裁剪倍率 $s$ 对 `detail_heavy` vs `context_heavy` 子集准确率与有效分辨率的影响曲线；
     * `budget_vs_acc.png`：总视觉 Token 预算 vs `Acc@0.5` / `Acc@0.75` 对比曲线；
     * `qualitative_cases/`：至少 10 张典型案例拼图（重点挑选：① 紧裁丢参照物错、扩裁修对；② 扩裁变模糊错、紧裁修对；③ 共同失败案例归因）。

---

## 5. 第一阶段最终交付检查清单（Definition of Done）

执行 AI 在宣告第一阶段完工前，必须逐项核对以下交付物：
- [x] `src/` 下所有模块代码整洁、无硬编码绝对路径（路径均由 YAML/CLI 传入），`pytest tests/` 全部通过。
- [x] `requirements.txt` 已记录本机实测跑通的精确依赖版本。
- [x] `outputs/data_check/` 包含 RoboRefIt 坐标核验图且确认无坐标翻转错误。
- [x] Stage 1 粗定位缓存（`outputs/cache/stage1_*.jsonl`）已生成，所有显式规则对比严格复用同一份粗定位输入。
- [x] 每组实验均保存了逐样本 `predictions.jsonl`（含真实 `visual_tokens` 审计值）与 `summary.json`。
- [x] `outputs/PHASE1_REPORT.md` 与 `outputs/figures/` 核心图表已生成，并清楚回答三个核心问题：
  1. 同等总预算下，两阶段粗到细裁剪相比单阶段全图是否有效（$\Delta \text{Acc@0.5}, \Delta \text{Acc@0.75}$）？
  2. 在 `detail_heavy` 与 `context_heavy` 两个子集上，是否清晰观测到了“紧裁 vs 扩裁”的权衡现象？
  3. 事后 `BestOfFixedScalesOracle` 相比最优单一固定倍率有多大提升空间（即第二阶段引入轻量学习选择器的收益空间有多大）？
