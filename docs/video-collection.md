# 批量采集视频角色评论

从仓库根目录执行。需要 Python 3、ffmpeg 和 ffprobe。B 站下载另需 yt-dlp。

```sh
python3 -m venv build/fish-env
build/fish-env/bin/python -m pip install -U yt-dlp
mkdir -p datasets/text/corpus/video
```

把视频放入 `datasets/text/corpus/video/list.txt`，一行一个 BV 号、B 站完整视频链接或本地视频路径。保留链接的 `?p=2` 可选择分 P，默认第一 P。空行和以 # 开头的行会跳过。也可以直接传多个视频或目录（只取第一层）。相对路径从清单所在目录算起。

```sh
build/fish-env/bin/python training/text/collect_video.py datasets/text/corpus/video/list.txt --persona all --dry-run
build/fish-env/bin/python training/text/collect_video.py datasets/text/corpus/video/list.txt --persona all --jobs 2
```

- 默认用鲸鱼看视频（whale），可查看[插件原文与本地版本](../datasets/text/persona/preview/video/README.md)。`all` 仅包含三个视频版本。旧群聊卡仍能按名称显式指定。每次请求默认分段随机抽 6 帧，每个角色采样一次。可重复传 `--persona passersby --persona share`。用 `--frames` 调整帧数，`--samples` 调整每个角色的独立采样次数，`--jobs` 控制并行视频数。
- `--dry-run` 只检查清单并估算采样数。`--prepare` 下载和试抽帧，不请求模型。正式采集优先读环境变量，其次读仓库根目录被忽略的 `.env` 中的 `DEEPSEEK_API_KEY=...`。请求按 API 用量计费，网络重试可能增加请求次数。
- [DeepSeek 视觉接口](https://api-docs.deepseek.com/guides/vision/) 接收标题（本地为文件名去后缀）、抽帧、可选说明和角色卡。不会发送音轨或自动转写。口播视频建议提供字幕。只在本地保存评论，不登录账号或发帖。

## 抽帧方式

默认把全片按时长等分，每段随机取一帧，按时间顺序发送。不同视频、角色和采样序号分别抽取。默认种子为 42，重跑同一命令会复现抽帧位置，便于续跑。更换 `--seed 123` 可换一组位置，画面变化会触发新的付费请求。用 `--uniform` 恢复每段取中点、所有角色共用画面的旧行为，不能同时指定种子。

例如 `--persona all --samples 2 --frames 6` 会抽取六组画面。用 `--prepare` 可试抽所有组，不调用模型。正例的 `frame_seconds` 记录成功取图的请求时间点（秒），`frame_seed` 为随机种子，均匀模式为 null。短视频或静止镜头仍可能得到相同画面。

## 可选字幕和真人对照

清单也可用 JSONL，每行一个对象。例如下面这一行展示字段格式，实际采集时替换成自己的内容。

```json
{"video":"./clip.mp4","note":"粘贴字幕或情节说明","controls":["人工核实过的真人评论"]}
```

`controls` 只进入负例，不发给模型。生成结果标 1，真人对照标 0。忽略潜水、空回复和截断，按正文去重，标签冲突时两边都排除。建议抽查内容是否贴合画面再训练。

## 输出和续跑

默认在 `datasets/text/corpus/video/` 生成 `samples.jsonl` 和 `errors.jsonl`。每次正式运行重建本批输出，独立批次用不同的 `--out`，或维护一份累计清单。部分失败时保留成功样本并返回非零。修正问题后重跑原命令，复用 `build/video-api/` 的下载及成功响应缓存。修改角色卡、画面或说明会产生新请求。增加采样次数只补新序号。

训练器按 question 分组，同一 BV 的各分 P 共用一个分组。单独训练需要至少十组，且训练、验证、测试分区各有正负例。没有真人对照时需额外提供含负例的训练 JSONL。显式传入文件会替代默认语料，多个文件可依次列出。

```sh
bash training/text/fetch-embeddings.sh
node training/text/train.mjs build/video-model datasets/text/corpus/video/samples.jsonl
```

## 固定数量的训练集

清单每行一个不重复的 BV 号。以下命令使用三张视频卡，每张卡为每个视频采集 20 条，按角色输出 JSON 数组。

```sh
build/fish-env/bin/python training/text/collect_quota.py build/popular/list.txt --count 20 --out datasets/text/collection/deepseek
```

每个视频分六段，每段预抽八个候选画面，每次请求从各段分别随机取一张。主人名为 wenxig。分享卡一半带提及，另一半不带，奇数时无提及多一条。其余两张卡不限制提及次数。跳过潜水和去掉标点、空格及大小写差异后的重复内容。补采会增加调用量。每组单次运行最多额外尝试 25 次，若退出码非零，查看日志中的缺口，重跑同一命令复用本地缓存。

输出中 `content` 和 `text` 都是评论原文，`question` 为 BV 号，`source` 为角色卡，`label` 为 1。另存标题、视频链接、提及标记、请求 ID、模型、抽帧位置和用量。每次导出会重建同名文件，独立批次应指定不同目录。训练器读取 JSONL 时需先将数组按行转换。

## 重新训练文本模型

从仓库根目录执行。准备好 `datasets/text/collection/human/` 中按分区命名的评论 JSON 和核对表，以及 `datasets/text/collection/deepseek/` 中的三份角色 JSON。训练只使用评论正文，生成样本的 BV 号取自 question。真人 JSON 缺少逐条 BV 时，按核对表中同分区的视频顺序及主、子评论总数分配。这个步骤依赖采集时的原始顺序，条数不匹配时会中止。

```sh
python3 training/text/prepare_comments.py
sh training/text/fetch-embeddings.sh
node training/text/train.mjs build/comments --splits datasets/text/collection/text-splits
```

采集及读取旧缓存时剥离开头的 `回复 @昵称 :`（兼容全角符号），保留正文中的 @ 提及。构建分区时对旧快照执行相同清洗，再清理固定主人昵称、跳过空正文，按 Unicode 规范化、忽略空白和大小写后的正文去重，标签冲突的正文两边都不使用。三个真人分区及生成视频分别按 BV 哈希排序，前 20% 测试、接下来 20% 验证、其余训练。同一视频的三个角色始终在同一组。保留 `datasets/text/collection/text-splits/videos.json` 和独立的 `human-test.jsonl`，清单有变化时禁止直接覆盖既有分区。

训练器对正负两类等权，正例中三个角色等权。验证集选择模型和阈值，测试集只用于最终评估。输出位于 `build/comments/`。更新内置模型时同步替换 `inference/text/style.json` 和 `training/text/results/report.json`，并用 JavaScript 参考实现刷新 Rust 测试中的分数。通用评分图不含训练权重。

## 另选三张带人物背景的视频卡

`--persona rich` 一次选用[小银鱼](../datasets/text/persona/video/rich/anchovy.txt)、[小满](../datasets/text/persona/video/rich/tide.txt)和[阿洄](../datasets/text/persona/video/rich/rewind.txt)。分别用 `anchovy`、`tide`、`rewind` 也能单独选卡。原来的 `--persona all` 仍只选原三张。以下两条命令分别用于预估和定额采集。

```sh
build/fish-env/bin/python training/text/collect_video.py build/popular/list.txt --persona rich --dry-run
build/fish-env/bin/python training/text/collect_quota.py build/popular/list.txt --rich --out datasets/text/collection/deepseek/rich
```

小满沿用分享卡的提及配额。输出文件名使用三张新卡各自的英文名。

## 40 个热门视频的第一批增量

`training/text/collect_increment.py` 读取本地首批 2,400 条 JSON 和原视频缓存，沿用这 40 个 BV 号。调用 DeepSeek 前确认本地视频与首批相同，尤其是多 P 视频和两部试看纪录片。每个视频的六张卡各生成 10 条。每次从六个时间段各选一张图。分享卡和小满各有一半样本省略提及。

| 文件 | 生成方式 | 数量 |
| --- | --- | ---: |
| original.json | 原三张视频卡 | 960 |
| rich.json | 三张带人物背景的卡 | 720 |
| guided.json | 引导先描述后表态 | 360 |
| fewshot.json | 提供四条节奏示例 | 240 |
| targeted.json | 约束并检查「我服」「我认」「我信」各 40 条 | 120 |

公祭、污染、事故和案件四个视频的定向名额与另外四个视频的引导名额互换。定向组保留模型原文，不合格时重新请求。每个位置单次运行最多尝试 12 次，已接受的结果保存在 `build/video-api/increment/`。原批次、真人对照和本批次之间按去除主人名、空白与标点后的正文去重，不检查语义相似度。

```sh
build/fish-env/bin/python training/text/collect_increment.py
build/fish-env/bin/python training/text/prepare_comments.py --with-increment
```

增量原文位于 `datasets/text/collection/deepseek/increment-01/`。第二条命令按已有 `datasets/text/collection/text-splits/videos.json` 核对视频分区，把两批正例与真人对照另存到 `datasets/text/collection/text-splits/increment-01/`。不带参数时仍只处理第一批。比较模型自然表现时请沿用原测试集，定向样本仅用于受控评估。

## 使用已提交的分区复现续训

从仓库根目录执行。Git LFS 保存去重后的训练、验证和测试正文及 BV 清单，原始采集文件无需下载。检查点与训练报告中的 `resume.sha256` 对应。

```sh
git lfs pull
sh training/text/fetch-embeddings.sh
node --max-old-space-size=4096 training/text/train.mjs build/comments-expanded \
  --splits datasets/text/comments --resume training/text/results/comments-base/style.json
```

[字符卷积模型](text-sequence.md)使用相同分区。两份按验证集误报预算选择阈值的线性权重位于 `training/text/results/linear-1pct/style.json` 和 `training/text/results/linear-strict/style.json`，可用 `text --model` 加载。它们对应的预算分别为 1% 和 0.1%，实际误报率取决于输入数据。

## 新增真人视频后续训

保留原始 `datasets/text/collection/text-splits/videos.json` 和本轮开始前的 `style.json`。真人核对表加入新视频后，用以下步骤代替上面的初次分区命令。复现本轮时，`build/comments/style.json` 应与报告的 `resume.sha256` 一致。

```sh
python3 training/text/prepare_comments.py --extend
node --max-old-space-size=4096 training/text/train.mjs build/comments-expanded \
  --splits datasets/text/collection/text-splits/expanded --resume build/comments/style.json
```

原视频分组不变，同文去重优先保留原视频。新增视频在各自分区内按 BV 哈希排序，测试和验证各取向下取整的 20%，其余用于训练。番剧区本次只有一个视频，全部进入训练集。六个角色在正例中等权。定向评论不进入训练、验证或主测试集，只有测试视频的定向评论另存到 `targeted-test.jsonl`。

续训从 v2 模型恢复稀疏权重和偏置，保留原字符分数并学习新的 BERT 投影增量。导出时两者合并到同一查找表。AdaGrad 累积量重新初始化，学习率为 0.06。验证损失连续四轮未改善时停止，在最佳轮次量化后用验证集选择阈值，最后读取 `test.jsonl` 评估。原测试集仍可单独用于同口径比较。
