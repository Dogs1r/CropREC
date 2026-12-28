# CropREC B 实验说明

我们训练轻量裁剪选择器。Qwen3.5-4B 冻结。视觉预算上限为 192，其中 64 用于全图粗定位，剩余 128 用于一张局部图。模型以自身粗定位生成动作，训练时用真实标注为下游预测评分。部署时不读真实标注。

[500 条表达的主评测](CROPVLM_RESULTS.md) · [250 条验证表达的裁剪诊断](CROPVLM_DIAGNOSIS.md)

## 环境和输入

在仓库根目录执行。服务器驱动支持 CUDA 12.8，使用 Python 3.12 及 configs/requirements_cropvlm_cu128.txt。原始 requirements.txt 针对 CUDA 13.0。脚本默认使用 .venv/bin/python，可用 PYTHON 覆盖。首次部署需要准备以下文件。

* data/model/ 存放 Qwen/Qwen3.5-4B，版本 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a。
* data/siglip/ 存放 google/siglip-base-patch16-224，版本 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed。
* data/roborefit/test-*.parquet 取自 IffYuan/Roborefit 的 data/，版本 46f0a34fed359e2879463b28f85f2a94c091424a。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements_cropvlm_cu128.txt
.venv/bin/python -c 'from src.data.roborefit import prepare; from src.pipeline.cropvlm import load_config; prepare(load_config())'
```

原始切分以 question_id 互斥，1200 条训练、250 条验证、50 条冒烟检查、500 条最终评测。禁止将评测结果用于拟合、筛选或调整策略。最终统计按原图文件内容检查训练与验证中的重复图片，并按图片成组抽样计算准确率差值的置信区间。该检查不能排除相似场景。

## 运行顺序

```bash
bash scripts/run_cropvlm_b.sh check
bash scripts/run_cropvlm_b.sh pilot
bash scripts/run_cropvlm_b.sh train
# 进阶实验，可单独运行。使用训练难例 64 条，每条采样 4 个框。
bash scripts/run_cropvlm_b.sh continuous
# 锁定模型以后先验证执行流程，再跑独立评测。
INCLUDE_CONTINUOUS=1 bash scripts/run_cropvlm_b.sh verify
INCLUDE_CONTINUOUS=1 bash scripts/run_cropvlm_b.sh eval
```

若未训练连续版本，省略 INCLUDE_CONTINUOUS。默认 BATCH_SIZE=64。奖励和特征可按样本 ID 续跑。中途请勿修改模型、批大小、动作定义、数据版本和配置，发生变更请使用新目录。不要并行写同一份 JSONL。测试只有在准备好旧版 outputs/ 清单时才运行仓库原有的旧版清单检查。

* check 比较三种单图预算及 1.8 倍裁剪，并用原始 Runner 在 5 条样本上检查单条与批量推理差异。BF16 批量运算可能改变解码结果。
* pilot 在训练集首批样本上生成 6 个动作的真实奖励。train 自动复用已有记录。几何策略先独立训练，随后一次性提取训练和验证的 SigLIP 特征，再做完整对照。
* 训练集与验证集的奖励按各自 JSON 清单独立生成。动作相同像素框在同一条表达内复用一次推理。不同表达各自计算，视觉成本始终包括粗定位。
* 评测先由冻结策略选择动作，再计算各个动作、同预算全图与可选连续框的实际预测。一次评测得到的 6 个结果用于可比对照与 Oracle 诊断。每个离散策略只按所选的一个动作计算指标。应区分离线评测实际使用的总算力、部署时单次观察成本以及不可部署的 Oracle。

## 方法约定

1. 六个动作依次为 1.2、1.8、2.5、3.5 倍、候选并集、首选框与全部可用参照物的并集。缺少参照物时最后一项回退至 2.2 倍。粗定位解析失败时以全图回退并记录标记。
2. 奖励为 IoU，加上达到 0.5 的 0.5 奖励与达到 0.75 的 0.25 奖励。SFT 用温度 0.25 的奖励软标签和交叉熵训练。选择器不读取 GT 派生的面积、分桶和命中标记。
3. 24 维几何特征取自预测框和置信度。文本组加入词数、关系与属性标记及 SigLIP 文本向量，PCA 在训练集上拟合到 64 维。视觉组再加入 13 个余弦相似度。每个模型的标准化统计量和 PCA 随权重保存。
4. 离散 GRPO 是枚举全部动作的适配版。先在同一样本的 6 个奖励中计算标准化优势，冻结上一轮策略，再按该策略概率对裁剪后的重要性比率目标求和，使用 SFT 参考策略的 KL 正则。另一条独立对照直接最大化期望奖励。两者从同一个 SFT 权重起步。
5. 检查点按验证 Acc@0.5、Acc@0.75、mIoU 依次选优，固定倍率对照也在验证集挑选。离散主结果在训练时写入 best.txt。连续框作为单独的进阶实验，不回头修改离散主结果。
6. 连续策略根据几何特征预测四边的独立扩张量，用训练集最优动作的扩张量做 SFT。在困难训练子集上采样一批真实裁剪结果，再做半在线策略优化。
7. 视觉 token 只统计 Qwen。SigLIP 测试时需要独立的额外计算，视觉组要编码全图和 6 张局部图。单样本开销请看 live_check.json。批量推理时间是摊销时间。

## 接入其他实验

```python
from src.pipeline.cropvlm import load_config
from src.pipeline.runner import Runner
from src.vlm.qwen_vlm import Qwen
from src.selectors.cropvlm_learning import load_selector
from src.selectors.cropvlm_continuous import load_continuous_selector
from pathlib import Path
import json

cfg = load_config()
folder = Path("outputs_v2/cropvlm_models")
name = (folder/"best.txt").read_text().strip()
selector = load_selector(cfg, folder/f"{name}.pt")
# 连续版本可用 load_continuous_selector(cfg, "outputs_v2/cropvlm_continuous/grpo.pt")
rows = json.loads(Path("outputs_v2/test_sanity.json").read_text())
result = Runner(cfg,Qwen(cfg)).run(rows,"b_demo",selector.name,192,selector=selector)
print(result)
```

冻结策略内部始终只返回一个 CropProposal。注入已加载的实例可避免逐样本重新初始化网络。若切换权重，请使用不同的实验名或输出目录，以免复用旧预测。

## 输出

所有大型数据、模型和预测保留在开发机，默认均在 outputs_v2/ 或 data/ 下，不随 Git 提交。

| 路径 | 内容 |
|---|---|
| b_sanity/ | 原始基座及单条推理检查 |
| cropvlm_cache/ | 训练与验证的 Stage 1 记录、六动作奖励、SigLIP 特征和缓存版本 |
| cropvlm_models/ | 9 个离散策略、训练曲线、验证集对照、最佳模型名 |
| cropvlm_continuous/ | 连续策略、困难训练样本采样与验证结果 |
| cropvlm_evaluation/eval_b192/ | 冻结评测、逐样本预测、汇总和报告 |
| logs/ | 各阶段日志及命令时间 |


## 5090 推理实现

本机 PyTorch 的 BF16 全块 Conv3d 耗时较高。批量推理中，当单个输入块的三维尺寸与卷积核相同，且步幅等于核尺寸、没有补零时，使用原始卷积权重和偏置做一次展平线性映射。参数与模型权重不变，BF16 的浮点求和顺序与批次形状可能影响输出。所有批量对照均使用同一实现。原始 Runner 单样本路径不受影响。设置 CROPREC_STOCK_CONV=1 可在单独的缓存目录中运行原卷积。完整检查以开发机的 50 条基座结果为准。


## 复核主评测与复现诊断

在仓库根目录执行以下命令。主评测复核需要前述训练、连续策略和 500 条评测结果。脚本检查所有预测框、权重哈希和预算，生成配对 IoU、覆盖率以及选择器耗时文件。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
d=scripts/cropvlm_diagnostics
for step in verify_final coverage_check selector_time; do
    .venv/bin/python "$d/$step.py" || exit 1
done
```

验证集诊断独立于最终评测。完成连续策略训练后即可运行以下命令。前 3 个脚本调用 GPU，后 4 个复算结果并生成图表。运行产物位于 `outputs_v2/b_diagnosis/`，包括 `paired.csv`、`summary.json`、`mechanism.json` 和交互式案例页 `cases.html`。单条预测保存在 `runs/`。请使用与原实验相同的 BF16 批量路径、64 的批大小及原始验证清单，脚本会核对重放结果。

```bash
export PYTHONPATH=. OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
d=scripts/cropvlm_diagnostics
for step in diagnose variants repair analyze mechanism budget cases; do
    .venv/bin/python "$d/$step.py" || exit 1
done
```

### 验证集诊断文件名

| 文件名 | 说明 |
|:--|:--|
| full64 / 128 / 192 / 256 | 对整张图使用普通单框提示，后缀是预算 |
| local64 / 128 / 192 | 64 粗定位后，使用原始连续 GRPO 选择的同一裁剪，后缀是局部预算 |
| center128 / repair128 | 原框等尺寸移动到真值中心附近，或先最大化交集再最小化移动量。两者均用真值 |
| gt128 | 首选候选框坐标换成真值，保留其他候选和参照物，再运行同一策略。只用于诊断 |
| dual64 / 128 | 64 粗定位，第二次输入局部图和全图，后缀是局部预算，全图另计 64 |
| gray64 | 与 dual64 完全相同的格式和预算，第二张图换成灰度值 127 的均匀 RGB 图 |
| coarse128 | 128 预算的候选与参照物提取；记录第一候选结果，供下两项复用 |
| high64 / 128 | 使用 coarse128 的候选，后缀是局部预算 |
| simple64 / 128 | 用 full64 / full128 的直接单框预测替代候选列表，无参照物，剩余 128 / 64 给局部 |
