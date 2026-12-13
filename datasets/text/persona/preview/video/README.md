# B 站视频评论提示词

以下来自公开插件，按用途选取，没有全站使用量排名。文件保留原文，仅供查阅。采集器加载的是另写的本地版本，只生成训练样本。

| 原文 | 上游位置 | 采集器版本 |
| --- | --- | --- |
| [鲸鱼看视频](鲸鱼看视频.md) | [dsh-bili-fish](https://github.com/XiaoyeCodes/dsh-bili-fish/blob/d67e522bcd01a8d5441f2d3f675abda847c90063/prompts/duty.md#L155-L182) 第 155–182、272 行，评论细节、用梗和邀请 | [whale](../../video/whale.txt) |
| [路人短评](路人短评.md) | [dsh-bili-whale](https://github.com/Alterssss/dsh-bili-whale/blob/e60852b303630764f3b74f9d36a16e825aeed3c3/behavior/public-comment.md) 公开评论规则全文 | [passersby](../../video/passersby.txt) |
| [喊主人来看](喊主人来看.md) | [dsh-bili-pond](https://github.com/YOYOLnFu/dsh-bili-pond/blob/57765435e33a8697c7f3b3b9f317c6146cd05faa/prompts/duty.md#L110-L123) 评论模式节选，结合第一份第 272 行 | [share](../../video/share.txt) |

第三份主要是触发条件。采集器只模拟其中的顶层分享，不做真实提及，不写楼中楼。第二份刻意弱化角色口癖，建议评估时单看它对真人短评误判率的影响。
