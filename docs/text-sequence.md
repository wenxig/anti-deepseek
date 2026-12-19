# 评论检测的字符卷积模型与两阶段复核

v1.3.0 默认使用内嵌的重训严格线性模型。去除首尾空白后，24 个 Unicode 码点以内使用较高的短评阈值。字符卷积模型适合单独试验小模型，或在更重视精确率时复核线性模型的初筛结果。两个入口共用一份 [sequence.onnx](../inference/text/sequence.onnx)。文件含词表、阈值和卷积权重，推理不需要 Python、外部模型或网络。

[扩充数据后的多架构实验](text-architectures.md)包含多尺度卷积、注意力池化和集成的训练、评测与独立试用方法。

## 运行

从仓库根目录执行。以下命令依次使用内置模型、单独使用卷积模型、用卷积模型复核。旧版 `--model 路径/style.json` 仍可用。

```sh
cargo build --locked
target/debug/anti-deepseek text '这段剪辑很有意思'
target/debug/anti-deepseek text --model inference/text/sequence.onnx '这段剪辑很有意思'
target/debug/anti-deepseek text --review inference/text/sequence.onnx '这段剪辑很有意思'
```

Rust 调用方可以将文件内容传给 `TextDetector::from_bytes` 或 `TextDetector::with_review`，创建后复用实例。CLI 的 `--model` 和 `--review` 互斥。C ABI 和 WASM 的默认入口也使用分长度阈值。

## 结构与决策

- 线性模型能记住常见的 1–3 字片段。卷积模型保留顺序和标点，使用宽度为 5 的两层卷积，分别观察最多 5 个和 9 个连续字符。两层输出都做带掩码的均值池化和最大池化，再由全连接层打分。前者反映整句分布，后者保留一次出现的强信号。
- 词表依据训练集字符频率构建。用项目已有的中文 BERT 词嵌入做主成分降维，得到 32 维初始向量，训练时一起更新。推理只查表和运行卷积网络。
- ONNX 输入 `ids` 为形状 `[batch, 128]` 的 int64。按 Rust 文本入口的规则去掉首尾空白，按 Unicode 码点切分。0 到 4 分别表示填充、未知、起始、结束、截断位置。元数据 `chars` 中的字符从 5 开始编号。正文超过 126 个码点时保留前 80、一个截断标记和后 45 个码点。输出 `score` 为每条评论的浮点分数。
- 单独运行卷积模型时使用 `threshold`。两阶段模式先用内嵌线性模型的默认阈值筛选。低于初筛阈值的评论直接放行，保留初筛分数。其余评论运行卷积网络，两个分数相加，再与 `reviewThreshold` 比较。复核阈值必须不低于两个初筛阈值。两条路径的分数只用于对应决策，不能解读为概率。
- 训练按验证集平均精度（AP）选轮次。卷积单模和严格复核分别按验证集 0.5% 和 0.1% 真人误报预算选择阈值。测试集只用于最终评估，实际误报率会随数据分布变化。更新任一模型后应重新校准复核模式。

## 训练与复现

先运行 `git lfs pull` 获取评论分区和模型，再运行 `sh training/text/fetch-embeddings.sh` 准备中文词嵌入。以下命令使用本次 Intel macOS CPU 训练环境的版本。复现需提供[本地增量数据](text-architectures.md#复现)。校准和评估还需 Node.js。

```sh
uv venv --python 3.11 build/text-v3/env
uv pip install --python build/text-v3/env/bin/python torch==2.2.2 numpy==1.26.4 onnx==1.17.0 onnxruntime==1.23.2
build/text-v3/env/bin/python training/text/prepare_expanded.py datasets/text/strict datasets/text/expanded/human.jsonl build/review-splits
build/text-v3/env/bin/python training/text/train_sequence.py build/review-splits build/text-v3 --epochs 4 --budget 0.005
build/text-v3/env/bin/python training/text/eval_sequence.py build/review-splits build/text-v3/sequence.onnx --calibrate build/text-v3/calibrated.onnx
build/text-v3/env/bin/python training/text/eval_sequence.py build/review-splits build/text-v3/calibrated.onnx
```

训练在输出目录保留最佳检查点 `best.pt`，含模型参数、优化器状态、词表和随机数状态。导出后对整个验证集比对 PyTorch 和 ONNX Runtime 分数。校准脚本只读训练集与验证集，把线性模型的 SHA-256、两种基线阈值和复核阈值写入新的图。最后一条命令核对线性模型摘要、视频清单、规范化正文去重和隔离，再输出各模式的测试集结果。
