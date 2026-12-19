# 扩充评论集的文本架构实验

## 测试结果

验证集选出的混合模型在测试集识别出 4,493 条 AI 评论，误杀 45 条采集评论。相对同数据重训的线性模型，净增 69 条识别，其中 55 条来自不超过 24 字的短评。按视频配对重采样 5,000 次，召回差的 95% 区间为 +0.37 至 +2.35 个百分点，误杀率差的区间为 −0.17 至 +0.12 个百分点，不能据此认定误杀率降低。

下表为各模型在验证集按 0.5% 预算校准后的测试结果。[升级前的默认模型](../training/text/results/previous/style.json)保持原阈值时，召回为 81.28%，误杀 35 条（0.384%）。混合模型相对它多识别 302 条，误杀也增加 10 条。v1.3.0 最终采用下文的重训严格线性版，优先降低短评误杀。

| 模型 | AP | 召回 | 识别数 | 误杀数 | 误杀率 |
|---|---:|---:|---:|---:|---:|
| 原线性模型重校准 | 0.9878 | 82.56% | 4,257 | 38 | 0.417% |
| 重训线性模型 | 0.9900 | 85.80% | 4,424 | 46 | 0.505% |
| 原 CNN 重训 | 0.9865 | 80.08% | 4,129 | 44 | 0.483% |
| 多尺度卷积 | 0.9870 | 80.22% | 4,136 | 44 | 0.483% |
| 注意力池化 | 0.9860 | 77.46% | 3,994 | 38 | 0.417% |
| 神经集成 | 0.9885 | 80.82% | 4,167 | 38 | 0.417% |
| 线性与神经集成混合 | 0.9925 | 87.14% | 4,493 | 45 | 0.494% |
| OjinjinNet Nano | 0.9347 | 51.16% | 2,638 | 49 | 0.538% |
| OjinjinNet Lite | 0.9503 | 58.44% | 3,013 | 50 | 0.548% |
| OjinjinNet Pro | 0.9492 | 60.88% | 3,139 | 45 | 0.494% |

Pro 比 Lite 多识别 126 条，少误杀 5 条。Pro 和本地混合模型均误杀 45 条，混合模型多识别 1,354 条。在不超过 24 字的短评上，Pro 只误杀 13 条，混合模型误杀 33 条，但 Pro 对短评的 AI 召回也更低（40.69% 对 79.08%）。

更严格的 0.1% 档下，混合与重训线性各误杀 9 条，召回分别为 76.57% 和 71.92%。在主档下，混合模型对路人角色（passersby）的召回只有 63.30%，游戏区的误杀率达到 1.24%（12/965）。整体误杀率不能代表每个分区。

[校准结果](../training/text/results/expanded/calibration.json) · [各预算和分组的测试结果](../training/text/results/expanded/test.json) · [模型文件](../training/text/results/expanded/)

## 数据与评测

在 [strict](../datasets/text/strict) 的 524 个视频上，加入 255 个美食、鬼畜视频的新增评论。去掉开头的回复标签和空正文，按 NFKC、大小写折叠和去空白后的正文全局去重。新增 63,663 条，只保留视频号、正文、标签和分区。采集评论按真人计，可能混有自动生成内容。

按新旧来源和分区分别对视频号做固定哈希抽样，目标比例为训练 85%、验证 10%、测试 5%。旧视频的验证和测试样本只从原来对应的分区抽取，其余划入训练。新训练的模型已见过旧测试集的一部分，不能再用完整旧测试集衡量泛化。原始分区文件不变。

| 分区 | 视频数 | 真人 | 其中新增 | AI |
|---|---:|---:|---:|---:|
| 训练 | 660 | 143,913 | 53,358 | 84,540 |
| 验证 | 80 | 14,996 | 5,883 | 10,304 |
| 测试 | 39 | 9,116 | 4,422 | 5,156 |

- 线性模型从头训练，使用现有 4,194,304 个哈希桶和折叠字向量，按验证损失选轮次。三个神经模型使用相同的训练集词表、BERT 字向量初始化、随机种子、优化器和四轮上限，按验证集平均精度（AP）选轮次。
- 原 CNN 是两层宽度 5 的卷积。多尺度模型参考 OjinjinNet Nano，在局部卷积后使用四路逐通道卷积，核宽和膨胀率为 (3,1)、(5,1)、(5,2)、(5,4)，先合并为宽度 17 的卷积核再计算。注意力模型参考 Lite 的四路池化，用局部卷积和单头自注意力编码，拼接首标记、均值、最大值和注意力加权结果。两者都只借鉴架构，未使用对方的训练权重或教师蒸馏。
- 神经集成取三个神经模型原始分数的均值，混合模型再与重训线性分数等权平均。每个候选在验证集按 0.1%、0.5%、1% 的真人误杀预算独立定阈值，同分样本整体处理。主指标为 0.5% 档召回，验证时按此指标选择候选，同分时看 AP。测试时锁定阈值，实际误杀率可能超预算。
- 外部对照使用 OjinjinNet v1.5.1 的 Nano、Lite 和 Pro 三款 INT8 模型的纯文本分数，不含昵称、等级、楼层等元数据。对方训练数据重叠情况未知。本地 AI 样本来自同一生成器的六种角色，测试结果不能外推到全部模型或对方的基准集。旧版默认阈值曾在包含部分本次测试视频的数据上检查过。

## 复现

使用[字符模型训练环境](text-sequence.md#训练与复现)。先从 Git LFS 取回数据与模型，并准备中文 BERT 嵌入。以下命令使用新的输出目录。本次新增的评论正文只保留在本地。复现训练需要提供增量文件 `datasets/text/expanded/human.jsonl`，或在首次生成时添加 `--cache build/bili-sep` 从本地采集缓存读取。

```sh
py=build/text-v3/env/bin/python
out=build/expanded-replay
"$py" training/text/prepare_expanded.py datasets/text/strict datasets/text/expanded/human.jsonl "$out/splits"
node --max-old-space-size=4096 training/text/train.mjs "$out/linear" --splits "$out/splits" --fit-only
for model in cnn multiscale attention; do
  "$py" training/text/train_sequence.py "$out/splits" "$out/$model" --architecture "$model" --epochs 4 --budget 0.005
done
```

可选的外部对照需要单独提供源码和解压后的模型目录。Pro 使用[官方 v1.5.1 发布包](https://github.com/LiJiaHua1024/OjinjinNet/releases/tag/v1.5.1)中的 `ojinjinnet-pro-int8-v1.5.1.zip`，SHA-256 为 `b43e2b6ea7179f029aa93004a02bd1e2fc499f47fbc2a43d26f24d43c73e5c14`。若跳过此步，后续两条评测命令同时去掉 `--references nano lite pro`。

```sh
for split in valid test; do
  for model in nano lite pro; do
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.temp/OjinjinNet/src "$py" training/text/score_reference.py \
      "build/oj-comparison/$model" "$out/splits/$split.jsonl" "$out/$model-$split.json"
  done
done
```

```sh
"$py" training/text/compare_architectures.py "$out" valid --references nano lite pro
"$py" training/text/compare_architectures.py "$out" test --references nano lite pro
```

校准写出 `calibration.json` 和 `models/`，评测核对训练输入、校准输入和权重摘要后写出 `test.json`。单个模型可用 Rust CLI 的 `--model` 参数，集成使用离线 Python 脚本逐行输出结果，需要 Node.js 和 ONNX Runtime。集成对全部评论计算所有分支分数，不能用 CLI 的 `--review` 代替。

```sh
models=training/text/results/expanded
target/debug/anti-deepseek text --model "$models/style.json" '这段剪辑很有意思'
target/debug/anti-deepseek text --model "$models/attention.onnx" '这段剪辑很有意思'
"$py" training/text/score_ensemble.py "$models" "$out/splits/test.jsonl" --model hybrid
```

## Pro 短评蒸馏

**保留原混合模型。** 验证集选出的 10% 蒸馏方案在测试集上比原混合模型多识别 4 条 AI 评论、多误杀 1 条。按视频配对重采样 5,000 次，召回差的 95% 区间为 −0.11 至 +0.38 个百分点。与同样微调但只用真实标签的混合对照相比，多识别 9 条、多误杀 1 条，召回差区间为 −0.07 至 +0.66 个百分点。两项差异都不足以确认提升。

本轮只评估不超过 24 字的短评。先前 Pro 的 40.69% 和混合模型的 79.08% 使用全长验证集阈值。本轮统一改用短评验证集（5,910 条 AI、10,108 条采集评论）按 0.5% 误杀预算独立定阈值，再应用到同一短评测试集（2,873 条 AI、6,447 条采集评论）。Pro 的召回提高伴随误杀从 13 条增加到 41 条，来自阈值改变。沿用上轮的留出视频，属于探索性复测。

| 方案 | 短评召回 | 识别数 | 误杀数 |
|---|---:|---:|---:|
| Pro | 53.15% | 1,527 | 41 |
| 原 CNN | 67.14% | 1,929 | 28 |
| 只用真实标签微调 CNN | 67.21% | 1,931 | 24 |
| 10% 蒸馏 CNN | 67.07% | 1,927 | 26 |
| 30% 蒸馏 CNN | 65.44% | 1,880 | 25 |
| 原混合模型 | 77.20% | 2,218 | 28 |
| 混合模型换入只用真实标签微调的 CNN | 77.03% | 2,213 | 28 |
| 混合模型换入 10% 蒸馏 CNN | 77.34% | 2,222 | 29 |
| 混合模型换入 30% 蒸馏 CNN | 77.34% | 2,222 | 28 |

从 660 个训练视频按正文哈希抽取真人和 AI 各 8,192 条。用两类训练样本的 Pro 分数中位数的均值校正教师偏置，温度为 2。损失为真实标签交叉熵与软标签交叉熵的加权和，软标签项乘温度平方。三组从同一原版 CNN 检查点出发，固定随机种子和样本顺序，AdamW 学习率 0.0005，微调三轮，按短评验证 AP 选轮次。混合时只替换 CNN 分支，按验证集混合召回在两个蒸馏权重中选出 10%。推理不需要 Pro。

[学生权重与报告](../training/text/results/expanded/distill/) · [测试明细](../training/text/results/expanded/distill/test.json)。在上文完成训练和 Pro 对照后运行以下命令。

```sh
"$py" training/text/distill_pro.py "$out" prepare
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.temp/OjinjinNet/src "$py" training/text/score_reference.py \
  build/oj-comparison/pro "$out/distill/short.jsonl" "$out/distill/teacher.json"
for stage in train valid test; do
  "$py" training/text/distill_pro.py "$out" "$stage"
done
```

## 混合模型蒸馏与短评低误杀方案

**优先降低短评误杀时，建议使用[严格线性版](../training/text/results/expanded/strict/style.json)。** 去掉两端空白后不超过 24 个 Unicode 码点的评论使用更高阈值。长评沿用各模型原阈值。以下结果来自同一批已多次评测的留出视频，属于探索性复测。短评测试集含 6,447 条采集评论、2,873 条 AI 评论。低误杀事件很少，实际部署前仍需新视频验证。

本次选用 0.05% 短评验证误杀预算，每个模型在 10,108 条验证采集短评上误杀 5 条。全量测试保留长评的判定，未按测试结果重新设阈值。

| 方案 | 短评误杀变化 | 短评召回变化 | 全量误杀变化 | 全量召回变化 |
|---|---:|---:|---:|---:|
| 升级前的线性权重 | 25 → 1 | 70.45% → 39.33% | 35 → 11 | 81.28% → 63.94% |
| 重训线性 | 31 → 1 | 77.17% → 51.06% | 46 → 16 | 85.80% → 71.26% |
| 混合教师 | 33 → 4 | 79.08% → 55.45% | 45 → 16 | 87.14% → 73.97% |
| 原 CNN | 32 → 5 | 69.58% → 42.36% | 44 → 17 | 80.08% → 64.91% |
| 30% 蒸馏 | 35 → 5 | 68.95% → 47.16% | 47 → 17 | 79.52% → 67.38% |
| 70% 蒸馏 | 34 → 6 | 68.36% → 47.41% | 44 → 16 | 79.62% → 67.94% |

混合教师给自身训练过的 228,453 条训练评论打分。两个 CNN 学生均从头训练，使用同一初始化、批次与四轮上限，温度 2，蒸馏损失权重分别为 30% 和 70%，其余为真实标签交叉熵。沿用全量验证集 0.5% 档选出的 70% 学生。普通阈值下相比原 CNN 同样误杀 44 条，少识别 24 条。严格短评策略下比原 CNN 多识别 145 条 AI 短评、多误杀 1 条，仍未超过重训线性模型。

本地 Intel Mac CPU 对 14,272 条评论整批计时，预热一轮后交替顺序测三轮取中位数。包含文件读取、模型加载、编码及推理。ONNX 使用 Python ONNX Runtime 两线程，线性使用 Node.js，混合包含两条路径。70% 学生 653,644 字节、0.878 秒，原 CNN 0.897 秒，重训线性 1.009 秒，混合教师 7,585,560 字节、4.785 秒。测的是原阈值离线流程，不能视为 Rust 或手机单条延迟。

[校准结果](../training/text/results/expanded/strict/short-valid.json) · [严格测试](../training/text/results/expanded/strict/short-test.json) · [原阈值与短评独立校准](../training/text/results/expanded/strict/test.json) · [批量耗时](../training/text/results/expanded/strict/benchmark.json)

严格线性版使用 JSON v3，由本次更新的 Rust 和 JS 文本入口读取，旧版程序需重新构建。v1.3.0 已将重训严格线性版内嵌为默认模型。混合和蒸馏版使用下面的 Python 入口应用短评策略，单独加载学生 ONNX 仍使用原全量阈值。

```sh
cargo build --locked
strict=training/text/results/expanded/strict
target/debug/anti-deepseek text --model "$strict/style.json" '这段剪辑很有意思'
"$py" training/text/strict_short.py "$strict" score --model hybrid --source "$out/splits/test.jsonl"
"$py" training/text/strict_short.py "$strict" score --model kd70 --source "$out/splits/test.jsonl"
```

复现实验时先完成上面的扩充数据训练及校准，在同一个输出目录执行以下命令。输出位于 `$out/models/strict`。

```sh
for stage in teach kd30 kd70 valid test benchmark; do
  "$py" training/text/distill_hybrid.py "$out" "$stage"
done
for stage in valid test package; do
  "$py" training/text/strict_short.py "$out" "$stage"
done
```
