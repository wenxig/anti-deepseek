# DeepSeek 五人设群聊风格识别器

把 `detector.html` 复制到手机，用支持 JavaScript 的浏览器打开，粘贴一段中文并点击「判断风格」。页面内嵌了特征提取器和模型权重，可离线使用。命令行和网页使用同一个推理实现。

## 本地使用和训练

需要 Node.js 20 或更新版本，无 npm 依赖。在仓库根目录运行文本预测：

```sh
node scripts/predict.mjs '粘贴待判断的文本'
```

仓库包含离线网页和推理权重。`data/` 中的语料、`deepseek-images/` 中的图片及 `persona/` 下的 TSV 场景样本由本机保存。重训和评测前，请先将所需语料放到这些路径。准备好文本语料后运行：

```sh
sh scripts/fetch-embeddings.sh  # 首次训练时下载并缓存中文字符嵌入
node scripts/train.mjs
node scripts/eval-persona.mjs
node scripts/build-page.mjs
node scripts/bench.mjs
```

命令行也支持从标准输入读取文本。`likeDeepSeek` 是二元判断，`score` 是线性模型的原始分数，高于或等于 `threshold` 时输出真。分数没有校准为作者身份概率。

## 模型和推理

训练器固定验证集，用相同随机种子对比半量和全量训练数据，分别试验 2¹⁶、2¹⁸、2²⁰、2²² 个字符哈希桶。四种容量都使用同一套 BERT 字符向量。字符特征由带类别权重的逻辑回归通过稀疏 AdaGrad 学习。预训练通道读取 bert-base-chinese 中 8,000 个单码点词条的 768 维冻结向量，并对这些向量的均值学习线性投影。按验证集类别平衡损失早停，再按导出模型的验证集平衡准确率选择容量与阈值。详细的候选结果在 `model/report.json`。[预训练权重来源](https://huggingface.co/google-bert/bert-base-chinese/tree/8f23c25b06e129b6c986331a13d8d025a92cf0ea)

离线推理使用 int8 字符 n-gram 权重。由于向量均值和投影都是线性运算，导出时可预先算出每个字符的贡献并存为 float32。输入时只需对命中的字符查表求平均，再与 n-gram 分数相加。训练器会逐条对比验证集上的投影与导出结果。长文本取开头、中间和结尾三个窗口，共最多 480 个 UTF-16 码元。

## 五种角色的训练与测试

五种人设及无人设 DeepSeek 回复均为正例。按来源的正例总权重为 01＝8、03＝5、无人设＝04＝05＝1、02＝0.5；负例总权重与正例相同。长度先验跳过空白，按 Unicode 码点计数，超过 15 字给 AI 分数加 0.35，不足 15 字减 0.35，正好 15 字不调整。文件名及采集命令使用下列标识。

| 标识 | 角色 | 回复数据 |
| --- | --- | --- |
| xiaojingyu | 原版小鲸鱼 | data/persona.jsonl |
| deepsleep | 蓝色大肥鱼 | data/deepsleep.jsonl |
| proplus | 小鲸鱼proplus+ | data/proplus.jsonl |
| roast | 嘴臭鲸鱼 | data/roast.jsonl |
| sunba | 孙吧 | data/sunba.jsonl |

原版角色提示词保存在 `persona/prompt.txt`，其余提示词在 `persona/<标识>/prompt.txt`。各场景向官方 deepseek-flash 发送完整 system 提示词与一条 user 消息，关闭思考。模拟发送文字、拍一拍及表情工具，记录返回的模型名、请求 ID、提示词哈希和文字。纯文本按行拆分，send_message 按数组元素拆分。评测覆盖单轮文字消息，真实 QQ 群的图片、跨轮记忆和互动行为尚未验证。

角色基础语料只读取标记为 dev 的场景，内部再划分训练、验证与开发测试集。同一场景在所有角色中共用分区。最终独立评测使用预先标为 test 的场景，报告在 `model/persona-test.json`。总体结果中，同一场景的同一条对照仅计一次，另按角色和对照来源统计；unseenText 专门统计开发集未出现过的文本。

额外从 LCCC-base 的 valid 分区抽取 1,536 条对照，排除与五份角色语料完全相同的上文和消息。1,280 条仅加入训练，256 条用于额外误报检查（humanAudit）。权重与阈值冻结后，再用其中 40 条上文向五种角色逐一采集回复，构成 freshMatched 测试，独立于前述开发和测试场景。每种角色的 `--audit` 采集结果位于 `data/audit/`。

原始对照使用 LCCC-base 的公开中文社交对话和 Codex 编写的同题回复。蓝色大肥鱼另有游戏群场景，后三份角色卡另有称赞、玩笑、质疑和争执场景。角色间复用场景以控制话题差异。[LCCC 数据说明](https://huggingface.co/datasets/thu-coai/lccc)

已采集的数据支持离线重训，首次重训需先运行上方嵌入下载命令。要重新采集某份角色卡，先准备 `persona/` 下对应的 TSV 场景样本，再设置环境变量 `DEEPSEEK_API_KEY` 并运行 `python3 scripts/collect_persona.py --persona sunba` 等对应命令。采集器按完整请求的哈希复用缓存。

另纳入原有通用问答中带 DeepSeek 来源的 220 条回复，以及通过 --expand 分别为 01 和 03 采集的额外群聊回复。用户提供的 B 站评论按正文去重，视频 1、4、5 用于训练，视频 2 用于验证，视频 3、6 用于测试。第 4–6 个视频来自 Markdown，连续引用行组成一条评论，保留评论内换行并还原转义标点。仅使用评论正文作为输入。

旧的通用问答权重与报告保存在 `model/general/`。那批数据来自 [HC3](https://github.com/Hello-SimpleAI/chatgpt-comparison-detection) 和 [GPT-4-LLM](https://github.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM)，后者有研究用途限制。

## 更换样本

每行一个 JSON 对象。将同题回答写入相同的 question，以防止它们分到训练和测试两边。每个分区都需要两个类别。

```json
{"question":"同一个问题","text":"实际回答的正文","source":"来源名","label":1}
```

1 表示目标风格，0 表示对照。训练默认读取五份人设的开发场景，也可以自行指定输出目录及一份或多份 JSONL。网页打包命令读取 `model/style.json`。

```sh
node scripts/train.mjs model my-samples.jsonl
node scripts/build-page.mjs
```

## 重建旧的通用问答语料

已有数据可以直接训练。重新采集需要 Python 3 和环境变量 `DEEPSEEK_API_KEY`，会产生 API 用量。缓存存于 `build/deepseek-flash-v1/`，重复运行会复用成功的请求。首次重建可运行：

```sh
mkdir -p build
curl -fL https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/open_qa.jsonl -o build/open_qa.jsonl
curl -fL https://raw.githubusercontent.com/Instruction-Tuning-with-GPT-4/GPT-4-LLM/main/data/alpaca_gpt4_data_zh.json -o build/alpaca_zh.json
python3 scripts/collect.py build/open_qa.jsonl data/style.jsonl --count 160
python3 scripts/collect.py build/alpaca_zh.json data/instructions.jsonl --corpus alpaca --count 60
```

## 图片角色识别

图片模型用于判断画面里是否出现 `deepseek-images/deepseek-turnaround.webp` 中的小鲸鱼。命令行只接收图片路径，输出 JSON。布尔值 `containsCharacter` 在 `present >= 0.5` 时为真。`present` 和 `absent` 分别表示包含和不包含角色的置信度，两者之和为 1。

在项目根目录用 Python 3.11 准备环境。首次运行下载固定版本的 CLIP 编码器并校验 SHA-256，之后可离线推理。

```sh
uv venv --python 3.11 build/image-env
uv pip install --python build/image-env/bin/python -r scripts/image/requirements.txt
sh scripts/image/fetch.sh
build/image-env/bin/python scripts/image/detector.py '/path/to/image.webp'
```

重训默认使用全部正例，以固定种子随机抽取 160 张对照图。可用 `--negative-limit` 调整抽样数。正例目录中须包含上面的角色设定图。`with-others/` 下的合照均按包含目标角色标记。按组划分训练、验证和测试集时单独抽取这类图片，同一 Pixiv 作品编号的图片放入同一分区。报告中的 `withOthersTest` 记录留出的合照总数和检出数。

```sh
build/image-env/bin/python scripts/image/train.py \
  --positive deepseek-images \
  --negative '/path/to/negative-images'
```

模型冻结 CLIP ViT-B/32 图文双编码器，把整图视觉向量、与参考图的相似度、与四条固定外观描述的相似度交给带类别权重的逻辑回归分类器。训练后将参考图向量和描述向量存入分类器，推理时只加载视觉编码器和分类器。感知哈希近重复图与已识别的同源变体按组划分，参考图所在组固定用于训练。推理时同时检查整图及四个重叠区域，取最高分。验证集用于 sigmoid 置信度校准，测试集单独评估。置信度受验证集中的正负例比例影响。[CLIP ONNX 权重来源](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523)

分类器位于 `model/image/classifier.npz`，训练时会将测试结果和错误样本写入本机的 `model/image/report.json`。本机分组清单、无法读取的图片清单和可复用的特征缓存位于 `build/image/`。

## 用户名分类

模型使用 scikit-learn 的 CART 决策树，输入是用户名中出现的 1 至 3 字符片段。`avatar_match` 表示名字更像头像匹配名单中的用户名，`control` 涵盖评论用户名和新增的鱼类用户名对照组。

在项目根目录安装依赖并预测或重训：

```sh
uv venv --python 3.11 build/username-env
uv pip install --python build/username-env/bin/python -r scripts/username/requirements.txt
build/username-env/bin/python scripts/username/predict.py '旅途中的大肥鱼'
build/username-env/bin/python scripts/username/train.py
```

训练先规范化并去重，排除跨标签重名，再按三份名单分层留出 20%。仅在训练集上用五折交叉验证按宏平均 F1 选择树深和最小叶节点样本数。词表和树一起保存在 `model/username/classifier.joblib`，各来源留出集的错误数和误判用户名会写入本机的 `model/username/report.json`。
