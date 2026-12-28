# 新增回放与取舍

按同一场的局数、比分和发球方去重。角度只认图卡。测速与弹道输入不使用带鹰眼轨迹的叠加图。视频位置按链接播放器计时，F 表示从 0 开始的原文件帧序号。

## 可单独测的底线慢放

[澳门世界杯，梁靖崑对奥恰洛夫](https://www.bilibili.com/video/BV1GM9EBuEha/)。2.50 秒核对局分 2 比 2、比分 10 比 11，48.10 秒读到 31.41°，77.29–79.35 秒为同一分底线慢放。此前只有短剪，现在找到可连续追踪的版本。镜头变焦，右侧边线在裁剪范围外。用可见的左右半台分界线、左边线、近远端线与网带校正。独立测试记录在 [macao](../macao/centers.json)。与开发集的固定镜头分列。

## 已读到角度，尚未满足完整配对

| 比赛或画面 | 核对到的读数 | 取舍 |
|---|---:|---|
| [成都混团，费利克斯·勒布伦对王楚钦](https://k.sina.com.cn/article_7879923909_m1d5ae18c503301royt.html) | [32.09°](https://k.sina.com.cn/article_7879923907_m1d5ae18c303301p34b.html) | 第三局 4 比 4。F090–091 离手是特写，F093 才切底线。保留 [14 个底线球心](cross_camera_uv.json)，不能直接拼入特写。 |
| [成都混团，关文皓](https://k.sina.com.cn/article_7879924061_m1d5ae195d03301qty2.html) | 33.03° | 第二局 5 比 2，F1395 有图卡。[另一版](https://k.sina.com.cn/article_7879923907_m1d5ae18c303301p0ky.html) 已经到 6 比 2。 |
| [澳门世界杯回放合集第一段](https://www.youtube.com/watch?v=JoP6eHjZtuE&t=2s) | 32.28° | 2 秒及 9 秒为重复图卡，只计一条线索。 |
| [澳门世界杯回放合集第二段](https://www.youtube.com/watch?v=JoP6eHjZtuE&t=15s) | 41.12° | 15 秒左右，球路叠加在画面上，无完整比分。 |

[高承睿对约奇克比赛集锦](https://www.youtube.com/watch?v=RIDV-nrb3x4&t=170s)约 170 秒第三局开始，189 秒转回直播已是 2 比 0。[转播商专题](https://www.youtube.com/watch?v=MaRHqTZ_xzI)和[赛况报道](https://sports.ltn.com.tw/news/breakingnews/5014210)记载两次挑战，当前地区无法播放专题。没有将合集里的角度分配给集锦里的球。

[成都混团筛查记录](screening.json) 另列重复版本、遮挡、缺少同球读数等情况。内部路径供本地工作区追溯，外部可按 source 链接查看。

## 国内回放

[福州赛区，谢昀熹对陈垣宇](https://k.sina.com.cn/article_7879923917_m1d5ae18cd03302jgz0.html) 的官方斜抛回放为 21.20°，在 26.23 秒附近。没有看到国际 TTR 标志。这条视频此前已知，本轮用冻结参数另测，不计为新发现或国际样本。

[全锦赛向鹏对林高远](https://www.bilibili.com/video/BV1WWUSzDE6Q/) 在 110.38 秒切到全景时已经离手。[周锦泉对温瑞博](https://www.youtube.com/watch?v=8cXse4UzF8M&t=533s) 的另一个版本也缺少 8 比 9 这一分。两条均未评分。

[周锦泉发球的另一版转播](https://www.youtube.com/watch?v=fw_6KKwOGAE&t=1432s)在 1432.54 秒切到底线，球经过白色场地文字后升出画面，看不清最高点。[女双回放](https://www.youtube.com/watch?v=VOKGEaDQ-d8&t=356s)在 357.20 秒切底线时已离手。两条都未计入精度统计。
