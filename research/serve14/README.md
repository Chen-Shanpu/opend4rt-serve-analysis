# 14 点点云配准实验

从仓库根目录运行 `python -B examples/serve14/recompute.py`，读取 14 次独立曝光的像素观测、相机内外参与离手时刻，并在同目录输出三维轨迹。该早期实验的坐标以上升高度为单位，和 TossScope 的米制测量分开记录。

`14点.csv` 与 `in_cloud.json` 保存与四维点云配准后的结果。`one/`、`registration/`、`stage/` 和 `physics/` 保留原研究中使用的求解、配准、可视化与敏感性分析脚本。完整制作依赖原有目录结构、本地录屏、帧缓存和模型输出。
