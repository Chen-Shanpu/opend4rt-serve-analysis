# TossScope 白底版演示

[观看或下载成片](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/download/tossscope-v1.0/TossScope_Demo_White.mp4) · [逐球数据和来源](measurements.csv) · [测角代码](../replay.py)

`film.py` 控制镜头、画面合成和误差图，`hero.py` 与 `series.py` 生成点云镜头，`ballcloud.py` 绘制球体真实查询。可在仓库根目录执行 `python -B research/replay.py` 核对视频中的角度、位移、球体权重及与回放的差值。

## 时间线

| 秒 | 内容 |
| --- | --- |
| 0–6.3 | 澳门原速发球，六路镜头展开 |
| 6.3–26.3 | 论文图 2 的 C3 实例、逐模块推演、源帧贡献和离手时刻 |
| 26.3–32.5 | 深度、112 个静态锚点、12 次球心观测 |
| 32.5–45.5 | M1 点云环绕、抛球上升段和回抛角 |
| 45.5–75 | M1、C3、C2、C1、C4、M2 依次与 TTR 对照，球体观测逐帧点亮 |
| 75–82.5 | 六次发球的轨迹对齐，按厘米展示并汇总逐球误差 |

成都四球采用 TTR 动态回放。C1 从最高点之后切入，C2、C3 和 C4 依据离手和最高点同步。澳门的 M1 使用短回放，M2 保留官方读数定格。回放按动作节点变速，具体帧号在 replay/index.json。主镜头继续环绕的素材是 scene/orbit.mp4。片尾误差图使用 0–1° 统一刻度，平均值按六次发球的绝对误差计算。

## 球体查询与拟合

橙色点为 OpenD4RT 逐次曝光、九点查询后保留的三维候选。ball_*.npz 含校准后的查询坐标、来源、权重及目标帧号。可在 numpy 中读取 xyz[source, tap, target, :] 和 weights[source, tap, target]，其中大于零的权重参与原算法的深度汇聚。xyz 在球台坐标系下沿用该次发球原有的整体光轴配准。unregistered_xyz 保存这一步之前的三维位置。点的位置独立于蓝色曲线上的逐帧坐标。

主镜头使用 I11 的上升段，F25、F26、F29、F30 共四次独立球心曝光，保留 77 个跨帧查询样本。球心观测和跨帧样本的数目分别计算。小窗使用输入原画和原相机，橙色圆圈指示图像球心，蓝色曲线为三维弹道的重投影。蓝色小环指示沿拟合线移动的位置。六球均保留配准后的查询散布。

人物和手臂用原片纹理增密，手部显示使用原项目 contact 层的离手深度先验。林诗栋主镜头以光流平滑帧间动作，另外五球固定在接近离手的曝光姿态供环绕观察。手部显示层没有参与球体查询或轨迹求解。

## 重剪条件

视频制作环境使用 Windows、FFmpeg、Segoe UI、Arial、Consolas、Noto Sans SC，以及 NumPy、SciPy、OpenCV、Pillow、PyMuPDF。独立重绘方法图还需 Matplotlib 和 ReportLab。编译好的图直接读自 `../Serve3D/paper/figures/pipeline.pdf`。

仓库仅分发制作代码及数值记录。`material.py` 说明原画裁剪与相机的对应关系，`review/review.json` 和 `replay/index.json` 保存时间码及取景范围。原始转播、输入裁剪、音频分轨与中间视频均未打包。重新剪辑需自行提供对应素材。运行 `python -B make.py` 会先列出缺少的文件，素材齐备后按时间线合成。
