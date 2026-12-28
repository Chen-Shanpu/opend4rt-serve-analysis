# OpenD4RT 乒乓球发球分析

[![CPU replay](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/actions/workflows/replay.yml/badge.svg)](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/actions/workflows/replay.yml)

## TossScope · 单目发球测角

[下载 Demo 视频（1080p，82.5 秒）](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/download/tossscope-v1.1/TossScope_v1.1.mp4) · [阅读论文](research/Serve3D/TossScope.pdf) · [论文源码](research/Serve3D/paper) · [逐球结果](research/demo/measurements.csv) · [复现实验](research/Serve3D/README.md)

**[1.1 逐帧复核](revision/)**　从 34.5 秒起，橙点由实拍球心及其余曝光预测的距离反投影得到，蓝线为原有的全帧三维拟合。右侧保留球面查询的纵深分布。六球角度及 TTR 读数沿用 1.0 版。可下载[逐帧复核表](revision/TossScope_Exposure_Checks.csv)。

TossScope 以球台为尺度参照，汇聚 OpenD4RT 对球体的跨帧三维查询，在重力与空气阻力约束下拟合球路。我们沿弹道移动起算点，并改变纵深初速，检验原机位上相近的投影能否对应不同的回抛角。

5 场比赛的 6 次固定机位发球按比赛分组留出。与 TTR 回放相比，平均绝对误差为 **0.577°**，最大为 **0.981°**，其中 5 球与 TTR 落在 30° 阈值的同一侧。开发时已知这六次回放的读数，同场两球始终一起留出。[逐折记录](research/TTR_endline_v5/validation.json) 包含每次训练与验证的划分。

```bash
python -m pip install -r requirements.txt
python -B research/replay.py
python -B research/Serve3D/analysis/infer.py --all --out predictions.json
python -B research/Serve3D/verify.py
```

第一条复算命令从三维端点计算六球角度。第二条用数值查询重新拟合九组配置。最后一条核对论文的统计表和配对实验。另有[白底视频的渲染代码](research/demo/)和[早期 14 点轨迹复算](examples/serve14/)。

## 早期双机位与单机位案例

球从手掌离开到最高点，整体偏离竖直方向多少度？这里用两次实拍发球分别展示双机位和单机位的求解过程。

仓库提供两套分析与视频制作流程。只有 CPU 时，可以直接用保留的球心、掌缘、相机标定和模型采样值复算。准备好对应原片、CUDA 环境和 OpenD4RT 权重后，可以从抽帧开始重建场景，导出视频。

| 案例 | 离手点到最高点的水平位移 | 上升高度 | 与竖直方向夹角 | 两个留出点的回投 RMS |
|---|---:|---:|---:|---:|
| [双机位 · 近景切全景](pipelines/dual/README.md) | 26.71 cm | 61.44 cm | **23.50°** | 0.933 px |
| [单机位 · 固定视角](pipelines/single/README.md) | 19.01 cm | 35.51 cm | **28.16°** | 0.308 px |

两行对应两次不同的发球。世界坐标系以台面中心为原点，X 沿端线，Y 指向远端，Z 向上。以最高点减去离手点得到位移，夹角按 `atan2(hypot(ΔX, ΔY), ΔZ)` 计算。回投 RMS 描述拟合轨迹投回原片后与观测球心之间的像素距离。

## 先复算数值

在 Python 3.12 环境中，从仓库根目录运行以下命令。安装依赖后可以离线运行。

```bash
python -m pip install -r requirements.txt
python examples/replay.py
python -m unittest discover -s tests -v
```

[复算说明](examples/README.md) 列出了各列数值的来源、离手点的求解方式、训练帧和留出帧。可以修改 `examples/single.json` 中的掌缘位置，或修改 `examples/dual.json` 中的跨机位时间约束，再运行脚本观察结果变化。

## 从视频重建

**双机位**　近景给出手掌和球心的相对位置，全景给出上升段与下降段的球心观测。两段画面先后出现，切镜处用近景离手线索和全景重力轨迹联合求解时间差。两路 OpenD4RT 分别生成逐帧点云，静态结构用于配准。球区查询另行校正运动尺度，最终用留出点检查回投误差。

**单机位**　先原速回放第 55–185 帧的裁剪画面，再从 32 个输入帧展示球心查询、八层交叉注意力和动态重建。离手时间由掌缘与球心距离的变化给出。单视角缺少独立的纵深观测，这个案例令 `Y = −1.37 m`，在端线所在的竖直平面内拟合轨迹。角度由此处的图像几何约束得出。

### 环境与输入

1. 运行 `python -m pip install -r requirements-render.txt`。视频制作使用 FFmpeg、ffprobe、libx264、OpenGL 3.3 和中文字体。若系统未安装 Noto Sans CJK SC，可通过 `CJK_FONT` 和 `CJK_FONT_BOLD` 指定字体文件。无桌面的 Linux 可按驱动支持情况设置 `GL_BACKEND=egl`。
2. 将对应的原始视频放到 `pipelines/dual/input.mp4` 或 `pipelines/single/input.mp4`。两套脚本使用各自录屏的帧号、裁剪范围和标注。换素材时，需要重选帧、球心、球台几何和相机参数，详见各自的工作流说明。
3. GPU 阶段使用 [Open-d4rt 的固定版本](https://github.com/Lijiaxin0111/Open-d4rt/tree/973eb25f6197085ed50ff30e4a49292c2e7370ef) 和 [32 帧权重](https://huggingface.co/Lijiaxin0111/OpenD4RT/tree/main/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG)。按上游项目说明安装其依赖和支持 CUDA 的 PyTorch。原实验使用 PyTorch 2.6.0、CUDA 12.4、FP32。

```bash
git clone https://github.com/Lijiaxin0111/Open-d4rt.git vendor/Open-d4rt
git -C vendor/Open-d4rt checkout 973eb25f6197085ed50ff30e4a49292c2e7370ef
```

将 `model.yaml` 和 `opend4rt.ckpt` 放在 `vendor/Open-d4rt/checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG/` 下。执行 `python tools/verify_model.py vendor/Open-d4rt` 可核对上游 Git 版本、配置文件是否存在及权重 SHA-256。

### 执行与续跑

`--plan` 仅打印执行顺序。去掉它后，脚本从第一步开始运行，任一阶段失败即停止。通过 `--from-stage` 和 `--until` 可以指定连续的阶段，包含首尾两步。每个阶段读取此前步骤写入的结果，重复执行时会更新同名输出。

```bash
python workflow.py dual --plan
python workflow.py single --plan
```

| 阶段 | 双机位 | 单机位 |
|---|---|---|
| 输入与求解 | `prepare → static → register → dynamic → measure` | `prepare → measure → infer → validate` |
| 渲染与导出 | `render → export → replay` | `render → export` |
| 输出 | `outputs/dual.mp4` 和 `outputs/dual-replay.html` | `outputs/single.mp4` |

单机位只运行像素测量、标定和拟合时，可以在 CPU 上执行到 `measure`。双机位在 `static` 与 `dynamic` 阶段各需要一次模型推理。已完成推理的项目可以直接从 `render` 续跑。

```bash
python workflow.py single --until measure
python workflow.py single --from-stage infer --repo vendor/Open-d4rt
python workflow.py dual --repo vendor/Open-d4rt --device cuda:0
```

两套视频都按 1920 × 1080、30 fps 编码，保留章节标记。双机位另导出可逐帧查看、旋转和缩放的离线 HTML，文件内嵌原片裁剪和点云。

## 仓库内容与验证范围

- [双机位工作流](pipelines/dual/README.md) 含裁剪、静态配准、动态查询、切镜时间求解和交互回放。
- [单机位工作流](pipelines/single/README.md) 含原速回放、[相机标定](pipelines/single/calib/README.md)、掌缘跟踪、敏感性分析和视频导出。
- [自动检查](.github/workflows/replay.yml) 编译 Python 源码，在 CPU 上重算两个案例，测试几何计算、留出帧、裁剪选择和执行顺序。GPU 推理与完整视频编码由本地流程执行。

本项目使用第三方实现 Open-d4rt。原始转播、输入片段、独立截图、模型权重和上游源码不随仓库分发。论文保留已排版的研究插图。演示视频通过 [GitHub Release](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/tag/tossscope-v1.1) 单独提供。
