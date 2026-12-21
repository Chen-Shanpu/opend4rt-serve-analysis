# 双机位发球分析

这套脚本复现同一段录屏中先近景、后全景的发球分析。画面在 A 第 492 帧与 B 第 493 帧之间切换。两路没有同步拍到同一时刻，无法进行逐帧双目三角化。原片帧号从零开始，录屏时间戳与运动拟合时间分开保存。

本例把 A 第 488 帧作为离手候选，利用 B 机位前 11 个球心的三维查询拟合轨迹。离手点到最高点的连线与竖直向上方向的夹角为 **23.50°**。

## 运行前准备

以下命令均在 `pipelines/dual/` 内执行，每行使用单独的 Python 进程。渲染模块会在进程中切换绘图函数，分别运行能避免彼此影响。

- 自备有使用权的同一份原片，放在本目录并命名为 `input.mp4`。原始编码画幅为 720 × 1600，按视频旋转元数据显示为 1600 × 720，采用可变帧率。不要先转为固定帧率。换用其他视频时，需要重新选择镜头、裁剪窗、标注和相机标定，还要修改按本例安排的渲染时间线。
- `measurements/` 只保留本例用到的相机参数、跟踪记录、时间、查询坐标和类别。没有放入外部任务包的脚本、模型源码、原片、抽帧、模型权重、推理缓存、字体或成片。
- Python 3.11 或更高版本。CPU 端使用 NumPy、SciPy、OpenCV、Pillow、Matplotlib、ModernGL。系统需有 FFmpeg、FFprobe 和可用的 libx264 编码器。OpenGL 需支持 3.3 和四倍多重采样，Linux 无显示器环境可设置 `GL_BACKEND=egl`，并提供可用的 EGL 驱动。
- 文字使用 Noto Sans SC，公式使用 Matplotlib 的 STIX。可用环境变量 `CJK_FONT` 和 `CJK_FONT_BOLD` 分别指定常规、粗体字体文件，字体集可用 `CJK_FONT_INDEX` 选择字体序号。
- CUDA 端需自行准备 [Open-d4rt 上游项目](https://github.com/Lijiaxin0111/Open-d4rt) 及其运行依赖。本次使用的接口版本为 `973eb25f6197085ed50ff30e4a49292c2e7370ef`，原始推理使用 PyTorch 2.6.0、CUDA 12.4、FP32。脚本引用了上游的内部查询函数，其他版本可能需要适配。
- 将同一版本的 `model.yaml` 和 `opend4rt.ckpt` 放在上游目录下的 `checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/`。权重大小为 13,950,006,682 字节，SHA-256 为 `1f63305422fdc2000b057fbbc1d37459ac1a8063bbfcd0e3b7d473f5485943f5`。脚本会核对权重摘要并严格加载参数。上游源码版本需自行核对。

## 按顺序复现

把命令中的 `/path/to/Open-d4rt` 替换为实际的上游目录。两次 GPU 命令支持 `--device cuda:0` 和 `--chunk 1024`，显存不足时可以减小分块大小。

```bash
python prepare.py
python gpu.py static --repo /path/to/Open-d4rt
python align.py
python fit.py
python release.py
python geomlink.py
python geomfusion.py
python motion_input.py
python gpu.py dynamic --repo /path/to/Open-d4rt
python dyncheck.py
```

`gpu.py` 是为发布整理的统一入口。两轮推理使用不同输入，静态阶段还负责运动拟合所需的两种局部球心查询。跨机器运行时保留本目录的相对层级。

| 阶段 | 输入和输出 | 检查方法 |
| --- | --- | --- |
| 抽帧和查询 | `prepare.py` 调用 `align_ref.py` 和 `roi.py`，产生 `source/451.png` 至 `535.png`、`align_388.npy`、`measurements/inference/input/shot_{a,b}.npz`、`shot_ref.npz` 及 `ball{128,192}.npz` | 两个主输入各 32 帧，RGB 为 256 × 256，A 有 34 个查询，B 有 49 个。早期静态参考从 A388 开始 |
| 静态推理 | `gpu.py static` 和 `dense.py` 产生 `model/` 下的 4 份稀疏结果、A482、B504、A388 三个关键帧和 A、B 两份逐帧稠密结果 | 稀疏坐标按时间、查询、坐标分量排列。主输入各有 32 张 256 × 256 三维图。各镜头原始深度没有共同的米制尺度 |
| 台角和配准 | `align.json`、`geomlink.json`、`geomlink.png`、`geomfusion.json` 和 `geomfusion.npz` | 使用近端左角、两条边和局部平面。白边内角及台沿下角仅作局部核对。编码器特征的最近邻只用于诊断，不参与配准 |
| 离手候选 | `fit.json` 与 `release.json` | 基于图像的初始对照解约为 23.26°，其中假设纵向初速度为零。最终轨迹另由 `dyncheck.py` 估计 |
| 动态输入 | `motion_a.npz`、`motion_b.npz` | A 裁剪框为 [360,114,1440,600)，B 扩展为 [486,114,1114,602)。静态 B 输入使用 [600,220,1010,570)，两者不可混用 |
| 动态推理 | `motiondecode.py` 生成 `motion/{a,b}_{temporal,surface}.npz`，`q5.py` 生成 `q5out/{a,b}_probe.npz`，`flow6.py` 生成 `{a,b}_flows.npz` | A、B 固定参考索引分别为 24、0。核对 A482 与 B499 的查询和交叉注意力。相邻帧前后向插值只供显示 |
| 最终轨迹 | `dyncheck.json` | 宽景、静态 B、局部 192 和局部 128 四种输入做尺度符号筛选。本例只有 192 像素裁剪通过前 11 点的筛选。若结果变化，先核查输入及模型版本 |

## 生成视频与交互查看器

```bash
python first7.py 0 50 input7
python match7.py
python fit7.py
python join7.py
python check6.py ../../outputs/dual.mp4 --a 60 135 1800 810 --b 404 108 1112 864 --source
python pack_replay.py
```

- `first7.py`、`match7.py` 和 `fit7.py` 分别输出 1,500、715 和 891 帧。共用的绘图代码在 `film.py`、`space.py`、`table3d.py`、`typography.py` 等模块内，旧版编号的模块仍提供镜头轨迹和渲染函数。
- `join7.py` 检查分段编码参数，生成带章节的 `../../outputs/dual.mp4`，全片 3,106 帧，1920 × 1080，30 fps，约 103.53 秒。它会完整解码并在本目录写入核对图 `proof7.jpg`。视频没有音轨。
- `check6.py` 将片头 6.4 秒逐帧还原到模型输入大小，在全部 64 个候选中核对帧序。应得到 A、B 各 96 帧通过，包含每个输入帧的三次显示。原始 PNG 裁剪的 RGB 误差应为零，压缩视频采用相似度核对。
- 全部中间结果生成后，`pack_replay.py` 使用 `inspect4.html` 构建 `../../outputs/dual-replay.html`。

## 复核重点与限制

原始实跑中，几何配准输入为 A 23,216 点、B 1,704 点。12 mm 体素融合后有 3,142 个占用体素，其中 271 个来自双机位。该计数只覆盖近端左角局部。点云间距受采样密度影响，无法替代真值误差。

最终拟合以重力约束运动，分别求解相机横向和深度方向的尺度。尺度修正只作用于被查询的局部球心。A488 和切镜间隔均带有先验。前 11 点的回投均方根误差为 0.52 像素，后两点 B507、B508 为 0.93 像素。水平位移为 26.71 cm，上升高度为 61.44 cm。把离手候选改为 A487 时，夹角变为 21.65°。

发布整理时用现有原片、实跑推理产物核对了输入重建、数值计算和三段渲染抽样。新整合的 GPU 入口尚未重新跑完整推理。缺少原片或权重时可阅读源码和测量数据，无法据此重新生成模型输出或完整视频。
