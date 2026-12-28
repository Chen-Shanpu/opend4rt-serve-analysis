# 逐帧球心与三维弹道

[下载 1.1 演示视频](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/download/tossscope-v1.1/TossScope_v1.1.mp4) · [逐帧复核表](TossScope_Exposure_Checks.csv) · [查看旧版](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/tag/tossscope-v1.0)

从 34.5 秒开始观察林诗栋的发球。蓝线是原论文拟合的三维弹道。橙色实心点是当前曝光的实测像素球心结合留帧预测距离得到的三维位置，周围的小点是同一深度截面上的采样范围。右侧原画给出同帧球心，下面的灰点保留经过原版公共偏移配准的球面查询距离。45.5 秒起逐球与 TTR 对照。

## 如何得到橙色点

1. 读取原有球台坐标和离手时刻。每次移除一个曝光，既移除以它为源的球体查询，也移除以它为目标的查询。使用剩余曝光重新汇聚深度、拟合初始状态、时间尺度和阻力轨迹。从预测位置得到到相机的距离。
2. 把被留出的原画球心反投影成单位射线，以第 1 步的距离恢复球心。实际九个输入采样像素的射线和球心法向截面相交，给出显示用的采样范围。每次曝光只算一个球心。
3. 用同一三维相机投影球心、场景与全帧拟合结果。蓝线和六个回抛角保持 1.0 版数值。重建球心没有向蓝线平移。首个镜头的人体、球心、原机位与蓝线共用动作时钟，随后转到离手附近姿态。其余五球在离手附近的曝光姿态上展示球路。

在 29 个上升段曝光中，反投影球心与完整拟合的三维距离 RMS 为 6.72 mm，最大 21.62 mm。这两组量共享视频特征、球台标定、离手时刻与动力学模型，距离描述内部一致性。使用实测射线的点按定义会投回观测像素，因此投影检验使用读入该像素前的留帧预测，像素 RMS 为 0.524 px。原始查询存在纵深漂移，原配准球心与蓝线之间的距离也收录在表中。这些复核没有提供独立的三维真值。

## 复现

在仓库的 `revision` 目录执行。数值复核只用 NumPy、SciPy 和 OpenCV。重剪另需 Pillow、Windows 字体（Noto Sans SC、Segoe UI、Consolas、Arial）、FFmpeg 和 libx264。原始转播未随包发布。视频脚本从 [1.0 成片](https://github.com/Chen-Shanpu/opend4rt-serve-analysis/releases/download/tossscope-v1.0/TossScope_Demo_White.mp4) 的输入画面取色，保留该版的开头、官方回放与音轨。将这个文件放在本目录并命名为 `original.mp4`。颜色只用于显示。

```bash
python -m pip install -r ../requirements.txt opencv-python==4.11.0.86 pillow
python -B crossfit.py
python -B textures.py
python -B scene_build.py
python -B compose.py
python -B verify_export.py
```

`crossfit.py` 单独运行即可生成 CSV。列 `registered_vs_fit_mm` 为原配准球心到完整拟合的距离，`backproject_vs_fit_mm` 为橙点到完整拟合的距离，`held_reprojection_px` 为留帧预测相对实测球心的像素误差，`held_vs_fit_mm` 为留帧预测与完整拟合的三维差异。`verify_export.py` 解码成片，按三维坐标计算标记在屏幕上的预期位置，并在该位置周围查找橙点。此步骤仅检验渲染与合成。

