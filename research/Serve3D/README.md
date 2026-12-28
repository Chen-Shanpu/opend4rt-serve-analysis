# TossScope

《基于弹道重定时的单目乒乓球发球测角与临界判别》

正文为中文匿名稿。八页正文包括十幅图、八张表。参考文献另页。图 2 从 C3 的 32 帧输入、时空查询和跨帧权重展开，展示掌球分离过程和两条不同弹道在原机位的重投影。论文中的 432 对弹道为受控的假设判别实验，真实比赛的六球数值单列。

[下载视频](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/download/tossscope-v1.0/TossScope_Demo_White.mp4) · [论文 PDF](TossScope.pdf) · [源码](paper/main.tex) · [比赛数据](../TTR_endline_v5/) · [逐球读数](../demo/measurements.csv)

## 从三维查询复算

从仓库根目录运行。前六组是固定机位发球。Z5 和 Z51 对同一段变焦视频采用两种处理，D1 为另一段国内赛事回放。推理使用已归档的相机标定、球心观测、起点校准量与 OpenD4RT 三维查询，运行时无需视频和 GPU。

```bash
python -m pip install -r requirements.txt
python -B research/replay.py
python -B research/Serve3D/analysis/infer.py --case C3 --out C3.json
python -B research/Serve3D/analysis/infer.py --all --out predictions.json
python -B research/Serve3D/verify.py
python -B -m unittest discover -s tests
```

[输入与输出](analysis/infer.md) 解释名义角、时刻扰动 T、速度扰动 V 和联合扰动 J。使用 `--out` 将重新计算的结果与归档表分开。复算与归档的末位可能随数值库和并行设置变化，自动测试核对 63 个角度和 27 个跨侧判断。

## 编译论文

在 `research/Serve3D` 下运行 `python -B build.py`。使用 XeLaTeX、BibTeX、ctex、xeCJK、unicode-math、hyperref 和 natbib。字体包括 Times New Roman、宋体、黑体、Calibri、Arial 及随源码提供的 STIX Two Math。论文的十幅成图已收录于 `paper/figures`，重编译无需转播素材。安装 Pillow 和 PyMuPDF 后可运行 `python -B verify.py --paper` 重编译并检查页数与引用。改稿前请保存 PDF，编译会更新同名文件。

## 数据与实验

- [数据说明](analysis/data-guide.md) 给出六球起点校准的复算步骤以及变焦样本的两个版本。
- 主实验在同一参考时刻重拟合，保留速度跨度 0.30 m/s 内的 25 条轨迹，再沿轨迹移动起算时刻。analysis/scope/decisions.csv 对应表 3、4，envelopes.csv 对应表 5。analysis/predictions.json 另保留端点三维坐标及投影距离。
- [速度与时刻的显式网格](analysis/profile/README.md) 包含 1,924 次求解。非零时刻行是重新施加先验的对照。主方法只读取 grid.csv 的 dt=0 部分。单球入口 infer.py 不读取此网格。
- [密网格核验](analysis/profile/mesh.md) 比较 25 点与 241 点速度网格，并用独立积分器核对两端的重定时结果。
- analysis/twins.py 根据真实机位的内外参构造时间、纵深和混合三类弹道对。候选对给定，假设等先验且独立高斯观测。analysis/scope/observation_policy.csv 对应图 9 与表 6、7，check_mc.csv 为每对 4,096 次独立判别的复核。analysis/simulation/ 提供使用相同相机与动力学的附加方向扫描。
- 图 1、2、5、10 分别由 teaser.py、pipeline.py、release.py、motion_figure.py 生成。图 3、4、6、8 由 plates.py 生成，图 7、9 由 design.py 生成。原画素材及影视出处见表 1、正文和 TTR_endline_v5/reference.csv。

开发集包括来自五场比赛的六次发球，方法设计时各回放读数已知。试验记录、来源和适用条件随包保留，供本地复核。
