# B 站评论采集器

从桌面 Release 包解压 `collect-bili`（Windows 为 `collect-bili.exe`），在有写权限的目录运行。采集器不依赖 Python、Bun 或模型权重。

```sh
./collect-bili --list-zones
./collect-bili
./collect-bili --export
```

首次运行按提示输入 SESSDATA，输入不会回显。也可通过环境变量 `SESSDATA` 提供。不要共享凭据、缓存或含用户名的原始数据。请遵守平台规则，仅采集获准使用的内容。

## 采样与续跑

- 默认遍历 [31 个新版投稿主分区](https://github.com/pskdje/bilibili-API-collect/blob/main/docs/video/video_zone_v2.md)及番剧、国创、纪录片、电影、电视剧、综艺。按搜索结果中视频的分区筛选 UP 主。新版分区缺失时查询视频详情，二级 ID 归入对应主分区。每个关键词最多查 50 页，冷门分区可能没有候选。
- 每区目标 15 位 UP 主。已被其他分区选中的 UID 和重复 UID 不占名额。每检查 30 位不同候选仍未满额，依次从 ≥200 万降到 ≥100 万、≥50 万、≥20 万，降档时先复查之前粉丝不足的人。候选池提前耗尽时只复查已有候选。最多探索 120 人，最后一档结束后按实际人数收尾。
- 沿用训练集时间范围，按北京时间取每位 UP 主在 2026-09-01 前最近的 15 条投稿，投稿不足 15 条则跳过。投稿不限分区。每条视频取前 3 页热评，每条主评论最多取 20 条子评论，仅保留 2026-10-02 前的评论。
- 同一工作目录下再次运行会读取 `build/bili-sep/`，保留 Python 版已选名单和已完成数据。不要同时运行两个采集器。要重新抽样，请换一个空工作目录。三个采集任务共用请求间隔和 412/429 冷却时间。
- 每条视频完成后落盘。每区采集结束和正常退出时汇总 ZIP。中断后可用 `--export` 离线重建。压缩包包含各分区 JSON 和 `核对表.tsv`，共用 BV 仅首次计入。所有分区选人结束且所选视频均完成时写入 `comments.zip`，退出码为 0。尚未完成时写入 `partial.zip`，退出码为 1。没有完成的视频时不生成压缩包。

## 从源码构建

在仓库根目录执行，使用与 CI 相同的 Bun 1.4.5。

```sh
(cd training/text/bili && bun install --frozen-lockfile && bun run tsc && bun test)
bun training/text/bili/build.ts
./build/collect-bili --help
```

也可以用 `bun training/text/bili/main.ts` 直接运行。构建脚本接受可选输出目录，默认写入当前目录下的 `build/`。推送版本标签时，现有发布工作流将采集器放入对应桌面平台的压缩包。
