# anti-deepseek项目文档

anti-deepseek针对 B 站评论区的文本、昵称和小鲸鱼头像提供本地分类。三项任务可以独立运行，输入和推理结果都保留在本地。项目提供桌面命令行、Rust 库和 C ABI。

## 快速开始

下载并解压对应平台的发布包。Windows x86_64、macOS arm64/x86_64、Linux arm64/x86_64 提供 CLI 和共享库。Android 提供 API 24+ 的 arm64-v8a、x86_64 共享库，iOS 提供支持真机 arm64 和模拟器 arm64/x86_64 的静态 `AntiDeepSeek.xcframework`。[GitHub Releases](https://github.com/wenxig/anti-deepseek/releases/latest)

在解压目录运行以下命令。Windows PowerShell 中将 `./anti-deepseek` 换成 `.\anti-deepseek.exe`。

```sh
./anti-deepseek text '首先，我建议你试试！'
./anti-deepseek username '旅途中的大肥鱼'
```

`text` 省略正文时会读取标准输入直到结束，适合从文件或管道传入内容。以下示例适用于 POSIX shell。

```sh
printf '%s\n' '首先，我建议你试试！' | ./anti-deepseek text
```

图片推理还需要从同一 Release 下载视觉编码器。`v0.2.0` 的附件名是 `encoder.onnx`，当前发布工作流使用 `image-clip-encoder.onnx`。将编码器放在本地，并将 `example.jpg` 换成要识别的图片。可用 Release 附件 `SHA256SUMS` 校验下载文件。[v0.2.0 附件](https://github.com/wenxig/anti-deepseek/releases/tag/v0.2.0) · [发布工作流](../.github/workflows/release.yml)

```sh
./anti-deepseek image --encoder encoder.onnx example.jpg
```

省略 `--encoder` 时会在当前工作目录查找 `encoder.onnx`。如果保留附件名 `image-clip-encoder.onnx`，直接通过 `--encoder` 指定该文件。CLI 接受本地图片路径，支持 JPEG、PNG、WebP、GIF、BMP 和 TIFF。

## 输出字段

每次成功调用会在标准输出写出一行 JSON。判定值取决于模型及其阈值。

| 命令 | 输出 | 判定方式 |
| --- | --- | --- |
| `text` | `likeDeepSeek`、`score`、`threshold` | `score >= threshold` 时判为目标文本风格。`score` 是模型分数，可为负数。 |
| `username` | `username`、`label` | `username` 回显原输入，`label` 为 `avatar_match`（头像匹配组的昵称模式）或 `control`（对照组）。 |
| `image` | `containsCharacter`、`present`、`absent` | `present >= 0.5` 时判为含有小鲸鱼角色，`absent` 等于 `1 - present`。 |

分类结果反映样本和目标特征的匹配程度。文本风格和昵称模式都可能误判。

## 文本阈值与独立导出

v1.3.0 的 CLI、C ABI 和 WASM 默认使用[重训严格线性模型](../inference/text/style.json)。去除首尾空白后按 Unicode 码点计数，最多 24 字使用 `shortThreshold`，更长使用 `threshold`。输出中的 `threshold` 是本条实际采用的值。调用方请使用 `likeDeepSeek`，避免缓存阈值。

独立使用 `text-personas.onnx` 时，保留原来的 `feature_ids`、`feature_values`、`codepoints`、`length_direction`，新增必填的 int64 标量 `raw_length`。它是去除首尾空白、尚未做 NFKC 或长文采样的原文码点数，包含内部空白。JavaScript 可用 `Array.from(text.trim()).length`。已有原生库和 WASM 的字符串调用接口不变。旧程序加载 JSON v3 权重时需要升级；新版支持读取 v1 和 v2。

## 模型与代码入口

| 模型 | 推理方式 | 运行所需文件 |
| --- | --- | --- |
| 文本 | 默认用字符 n-gram 和单字向量的线性模型。可选字符卷积模型或两阶段复核。 | 已内嵌 `style.json` 和 `score.onnx`。[可选模型和复核用法](text-sequence.md)需要从源码构建，并另备 `sequence.onnx`。 |
| 昵称 | Unicode 归一化后提取字符 n-gram，由 CART 决策树分类。 | 已内嵌 `tree.onnx` 和 `features.json`。 |
| 图片 | CLIP 视觉编码器处理全图和四个局部裁剪，分类器取最高分并校准。 | 已内嵌 `classifier.npz`，另外需要与之配套的 CLIP 视觉编码器。 |

发布工作流还会生成供独立集成使用的模型附件。`text-personas.onnx` 接收预处理特征，`username-tree.onnx` 需要配套的 `username-features.json` 生成特征。使用 Rust 库、CLI 或 C ABI 时，文本和昵称权重随二进制提供。[文本导出脚本](../training/text/export-personas.py) · [发布工作流](../.github/workflows/release.yml)

| 目录 | 内容 |
| --- | --- |
| `inference/shared/` | Rust 库入口、CLI、C ABI 和模型回归测试。 |
| `inference/text/`、`inference/username/`、`inference/image/` | 三项任务的推理实现和内嵌模型。 |
| `training/` | 数据准备、训练、模型导出和评估脚本。 |
| `datasets/` | 训练数据的目录约定、提示词和名单格式说明。 |

## 集成

- Rust 可通过 `anti_deepseek::text::DEFAULT.predict`、`anti_deepseek::username::predict` 和 `anti_deepseek::vision::ImageDetector` 调用。批量识别图片时可以复用同一个 `ImageDetector`。[Rust 库入口](../inference/shared/lib.rs)
- C ABI 接收以 NUL 结尾的 UTF-8 字符串。JSON 返回值由 `ad_string_free` 释放，每个成功打开的图片句柄用 `ad_image_close` 释放。错误对象包含 `error` 字段。[C 头文件](../inference/shared/include/anti_deepseek.h)
- Flutter 的原生库安装、Dart 封装和图片编码器打包步骤见集成指南。[Flutter 集成指南](flutter-integration.md)

## 构建与测试

源码构建前请安装 Git LFS，拉取推理权重，再在仓库根目录使用 Rust stable 构建。桌面 CLI 位于 `target/release/anti-deepseek`，Windows 下带 `.exe` 后缀。测试覆盖文本参考分数、昵称分类和空输入。

```sh
git lfs install --local
git lfs pull --include="inference/**"
cargo build --release --locked
cargo test --release --locked --test models
```

## 训练与评估

[原始分区](../datasets/text/strict)和模型权重通过 Git LFS 保存，v1.3.0 的增量训练及评测见[文本架构实验](text-architectures.md)。训练前运行 `git lfs pull` 获取全部文件。原始采集记录、昵称名单和训练图片仍保留在本地。

- 当前文本模型使用 B 站评论和 DeepSeek 视频角色回复，按视频留出验证集和测试集。[数据准备与复现](video-collection.md#重新训练文本模型)。旧群聊语料仍可用于单独训练。通过 `training/text/fetch-embeddings.sh` 准备训练用的中文 BERT 词嵌入。训练脚本生成 `style.json` 和评估报告。[训练入口](../training/text/train.mjs) · [已提交的评估报告](../training/text/results/report.json)
- 昵称训练读取三个 JSON 名单，按来源分层留出 20% 的样本用于测试，导出决策树和配套特征表。[数据格式](../datasets/username/README.md) · [训练入口](../training/username/train.py)
- 图片训练使用固定的 CLIP 编码器和本地正负样本，先把相似图片分到同一组，再切分训练、验证和测试集。训练脚本导出 `classifier.npz`，并记录测试结果和误判样本。[模型下载脚本](../training/image/fetch.sh) · [训练入口](../training/image/train.py)
