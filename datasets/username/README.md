# 用户名数据集

将三个 JSON 名单放在此目录。每个文件包含一个用户名字符串数组。

| 文件 | 用途 |
| --- | --- |
| `bilibili-avatar-matches.json` | 头像匹配组 |
| `bilibili-3546863961639203-comment-usernames.json` | 评论用户名对照组 |
| `bilibili-fish-usernames.json` | 鱼类用户名对照组 |

训练脚本按名单来源分层留出 20% 用于测试。三个 JSON 文件由 Git 忽略。
