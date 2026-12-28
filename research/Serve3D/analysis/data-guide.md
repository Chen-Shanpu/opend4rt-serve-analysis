# TossScope 数值复核

## 1. 数据范围

从仓库的 `research/` 目录执行以下命令。相机与球心位于 `TTR_endline_v5/cases/`。原始网络查询和对应哈希位于 `raw/`，帧号、裁剪窗口与归一化坐标位于 `metadata/`。三维点云保留数值坐标，移除了转播 RGB 和纹理。原始视频输入、截图包和本地媒体归档不在公开版中。

## 2. 只读检查

建议 Python 3.10 或以上版本。数值复核依赖 NumPy 和 SciPy，直接使用归档的 OpenD4RT 输出，可以在 CPU 上完成。以下命令不会重写比赛结果。最后两项分别检查随论文提供的配对消融及模拟 CSV。

```powershell
python -m pip install numpy scipy
Push-Location TTR_endline_v5
python -B -m unittest -q test_hand4 test_geometry test_evidence.Evidence.test_contact_rays test_validation
Pop-Location
python -B Serve3D/analysis/ablation/audit.py
python -B Serve3D/analysis/simulation/check.py
```

六球主表见 `comparison.csv`，比赛留出分折见 `validation.json`。按球等权的角度平均绝对误差，未校准为 1.271°，按比赛留出校准后为 0.577°。同一场的 I11 与 I13 始终同折。训练参数时排除了留出比赛，但六个参考读数在方法开发期已知。

## 3. 重新拟合

`python -B Serve3D/analysis/infer.py --all --out predictions.json` 重新求解九组配置。若要重新按比赛留出、拟合校准量并导出六球结果，请在工作副本中运行 `python -B TTR_endline_v5/run.py`。该步骤更新轨迹、冻结参数和统计表，保留原始网络查询。原始版本的表格与代码哈希配套，审查归档数据时请使用未重新写入的副本。

## 4. 论文插图

`Serve3D/paper/figures/` 提供编译所需的完整矢量插图。使用原画的制图脚本需另备合法取得的图像、相应模型输入和人物纹理。图 2 的制图脚本位于 `analysis/pipeline.py`，刷新素材需要 C3 的输入帧、相机与深度数据。

右下矩阵表示解码后权重的来源，灰格表示零权重，两种绿色区分同帧与跨帧。橙框标出 F184 列，百分数取该列实际权重。静态台面网格按实际坐标绘制 112 个锚点，单元格颜色随点数变化。

左上两个深度图使用 F179 和 F189 的解码深度及共用色标。球的像素轨迹来自以 F184 为源的中心查询，12 次曝光同序，覆盖到 F190。右上第三格把 F178 和 F181 的三维查询坐标映射到 RGB 三通道，并标出球心与掌缘的源位置。第四格在同一幅 F184 标定深度图上分别叠加名义弹道和纵深初速度增加 0.20 m/s 后重拟合的弹道，两个投影都使用原机位。伪彩图借用对应曝光的亮度和边缘引导显示插值，不参与测角。
