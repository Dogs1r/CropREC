# 模型选型调研与显存需求评估（2026）

本文档用于评估 **Where to Look Closer: Balancing Detail and Context for Referring Expression Comprehension** 项目在 2026 年底开源 VLM 生态下的底座模型选型与显存开销，供团队决策及工程实现参考。

---

## 一、能否采用更先进的模型（Qwen3.5 / Qwen3-VL）？

**结论：完全可以，且强烈推荐优先采用 `Qwen3.5`（原生多模态）或 `Qwen3-VL` 替代较老的 Qwen2.5-VL。**

### 1. Qwen3.5（2026 年 2–3 月发布，原生多模态统一架构）
* **核心升级**：Qwen3.5 不再区分纯文本版与 VL 版，而是通过 Early Fusion 实现**原生多模态**，结合 Gated Delta Networks 混合注意力机制，视觉理解、空间推理与结构化输出能力均显著强于前代。
* **原生 Grounding 能力**：内置 2D 目标定位能力，支持以 JSON 输出 `bbox_2d`，坐标规范为 **`[x1, y1, x2, y2]`（即 `[xmin, ymin, xmax, ymax]`）**，归一化到 **`[0, 1000]`** 尺度。
* **视觉 Token 预算精确可控**：视觉编码器采用 `patch_size = 16`、`spatial_merge_size = 2`，每 **$32 \times 32 = 1024$ 像素** 合并为 **1 个视觉 Token**（对比：Qwen2.5-VL 为 `patch_size = 14`，即 $28 \times 28$ 像素/token）。支持 `min_pixels` / `max_pixels` 动态分辨率缩放，非常契合本项目“严格控制总视觉输入预算”的实验设计。
* **推理控制**：支持 `enable_thinking=False` 关闭长思维链（CoT），在 REC 批量评测中可大幅缩短生成耗时、减少输出格式漂移。
* **官方 Hugging Face 模型族**：
  * Dense 系列：`Qwen/Qwen3.5-0.8B`、`Qwen/Qwen3.5-2B`、`Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-9B`、`Qwen/Qwen3.5-27B`
  * MoE 系列：`Qwen/Qwen3.5-35B-A3B`、`Qwen/Qwen3.5-122B-A10B`、`Qwen/Qwen3.5-397B-A17B`

### 2. Qwen3-VL（成熟稳健备选）
* **核心特性**：采用 DeepStack 多层视觉特征融合与增强 MRoPE，同样使用 `patch_size = 16, spatial_merge_size = 2`（$32 \times 32$ 像素/token），对 2D/3D 空间感知与目标定位有专项优化。
* **代表模型**：`Qwen/Qwen3-VL-4B-Instruct`、`Qwen/Qwen3-VL-8B-Instruct`。
* **定位**：如果在 `transformers` 版本兼容性或特定 prompt 下遇到 Qwen3.5 行为异常，`Qwen3-VL-4B-Instruct` 可作为无缝平替（二者视觉 token 机制与接口高度一致）。

---

## 二、显存需求量评估（结合本机 RTX 5080 16GB）

> 实测本机 GPU 为 **NVIDIA GeForce RTX 5080（16,303 MiB ≈ 16 GB VRAM，Blackwell 架构）**。
> 下表“推理总显存”已包含 **模型权重 + 视觉编码器 + 激活值 + 多图 KV Cache（单样本 batch=1，总视觉 token ≤ 2048，关闭长思维链）** 的保守估算，实际使用建议预留 10%~15% 显存余量。

| 模型 | 架构 | 权重 + 推理总显存（BF16） | 权重 + 推理总显存（FP8 / 8-bit） | 权重 + 推理总显存（INT4 / NF4） | RTX 5080 (16GB) 适配性 | 推荐用途 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3.5-4B`** | Dense 原生多模态 | **~10 – 12 GB** | ~6 – 7 GB | ~4 – 5 GB | **BF16 原生流畅运行** | **本机第一阶段主力首选** |
| **`Qwen/Qwen3.5-9B`** | Dense 原生多模态 | ~20 – 23 GB（OOM） | ~11 – 13 GB | **~7 – 9 GB** | **INT4/FP8 可运行**；BF16 需 24GB 卡 | 强底座对照 / 24GB 卡主力 |
| `Qwen/Qwen3.5-2B` | Dense 原生多模态 | ~5.5 – 7 GB | ~3.5 – 4.5 GB | ~2.5 – 3.5 GB | BF16 极速运行 | 快速调试 / 弱模型尺度对照 |
| `Qwen/Qwen3-VL-4B-Instruct` | Dense VLM | **~10 – 11.5 GB** | ~6 – 7 GB | ~4 – 5 GB | **BF16 原生流畅运行** | 稳健备选底座 |
| `Qwen/Qwen3-VL-8B-Instruct` | Dense VLM | ~18 – 21 GB（OOM） | ~10 – 12 GB | ~6.5 – 8.5 GB | INT4 可运行；BF16 需 24GB 卡 | 24GB 卡备选 |
| `Qwen/Qwen3.5-27B` | Dense 原生多模态 | ~56 – 62 GB | ~30 – 34 GB | ~17 – 20 GB | 不可行（需 ≥24GB/80GB 卡） | 实验室大显存服务器 |
| `Qwen/Qwen3.5-35B-A3B` | MoE (3B 激活) | ~72 – 78 GB | ~38 – 42 GB | ~22 – 24 GB | 不可行（需 ≥24GB/80GB 卡） | 实验室大显存服务器 |

### 为什么 `Qwen/Qwen3.5-4B` (BF16) 是本机最理想的课题底座？
1. **显存与精度最稳**：在 16GB 显存上无需量化即可跑全精度 BF16，彻底排除“4-bit 量化引起坐标抖动/格式错误”这一干扰因素，保证学术对比的纯净度。
2. **实验区分度更好**：4B 规模的模型在低分辨率全图下更容易暴露细小属性丢失与边界模糊问题，而在获得高分辨率局部裁剪后增益明显；同时它在标准高分全图下又有不错的空间关系理解力，不会出现“全图怎么看都全错”的情况。
3. **推理速度快，利于第二阶段构造 Oracle 数据**：第二阶段需要为数千条训练样本离线评估多种裁剪方案来构造轻量选择器的监督信号，4B 模型（配合 `enable_thinking=False`）单卡吞吐高，能把离线标注时间压在可接受范围内。
4. **可扩展到 9B 做泛化验证**：完成所有框架与方法对比后，在最终论文/报告中可额外用 `Qwen/Qwen3.5-9B`（4-bit/FP8 或租用单张 24GB 4090 跑 BF16）复验主结论，证明方法不局限于单一模型尺寸。

---

## 三、部署注意事项（供执行 AI 与团队参考）

1. **RTX 5080 (Blackwell `sm_120`) 环境要求**：需安装支持 Blackwell 架构的较新 PyTorch（如 PyTorch ≥ 2.7 + CUDA 12.8+），以及支持 `Qwen3.5` 架构的最新 `transformers`（建议从官方最新 release 安装并核验 `AutoModelForImageTextToText` 能否直接加载 `Qwen/Qwen3.5-4B`）。
2. **显存防护措施**：
   * 始终使用 `torch.inference_mode()`，绝不开启梯度计算（模型全程冻结）。
   * 显式关闭长思维链 `enable_thinking=False` 并限制 `max_new_tokens=256`（足够输出 JSON 候选框），防止模型吐出冗长推理文本导致 KV Cache 膨胀和评测变慢。
   * 单样本推理结束后如发现显存碎片增长，可定期执行 `torch.cuda.empty_cache()`。
   * 优先启用 SDPA / FlashAttention-2（若当前 CUDA/PyTorch 版本已编译适配）。
