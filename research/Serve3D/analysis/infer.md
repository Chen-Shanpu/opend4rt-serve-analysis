# TossScope 单球与批量推理

仓库 `research/` 已包含并列的 `TTR_endline_v5/` 与 `Serve3D/`。在 `research/Serve3D/analysis/` 下运行，保留 `profile/sweep.py`。需要 Python 3.10 或以上版本、NumPy 和 SciPy，仅用 CPU。

```powershell
python -B infer.py --case C1 --out C1.json
python -B infer.py --all
```

默认重写本目录的 `predictions.json`。可选 C1–C4、M1、M2、Z5、Z51、D1。前六项为固定机位。Z5 和 Z51 分别使用同一变焦回放的冻结版及重加权版，D1 为国内回放。九种配置对应八次发球。

脚本读取相机、观测、原始 OpenD4RT 查询与存档的起点校准量。Z51 还读取第一阶段留出残差确定像素权重。每种配置重新求一次名义解，把台长方向的初速度在名义时刻改动 ±0.30 m/s，按 0.025 m/s 递增，另求 24 个非零扰动解。只保留与名义投影的逐帧均方根距离不超过 0.30 px 的轨迹。时刻变化沿每条既有弹道移动起算点，顶点和观测时刻的位置保持不变。脚本不读取参考角、`grid.csv` 或预计算区间。

| JSON 字段 | 含义 |
|---|---|
| `cases.C1.nominal.theta_deg` | 名义起点至顶点的弦与竖直方向夹角 |
| `T` | 仅改变起算时刻，遍历合法时间范围 |
| `V` | 仅改变名义时刻的台长方向初速度 |
| `J` | 合并两种变化 |
| `lo_deg`、`hi_deg` | 各区间的最小与最大角度 |
| `low`、`high` | 对应解的三维起点、顶点、速度、起算时刻和误差 |
| `distance_px`、`reprojection_rms_px` | 分别与名义投影、实测球心比较的逐帧欧氏距离 RMS |
| `critical_time_ms` | 名义轨迹恰好达到 30° 时相对名义起点的时间偏移，区间内无跨侧时为空 |

当下界 ≤ 30° 且上界 > 30° 时记为跨侧。`crossing_type` 区分两项各自都能跨侧（`either_alone`）、只有时间项单独能跨侧（`time_only`）、只有速度项单独能跨侧（`velocity_only`）、须联合变化（`joint_only`）和未发现跨侧（`no_crossing`）。位置以球台中心为原点，单位为米，X 沿短边、Y 指向远端、Z 向上。

推理沿用已校准起点，适用于本次归档样本。区间描述特定扰动条件下的敏感性，不具有置信度含义。与 `scope/decisions.csv` 的 0.30 m/s 条目核对，九种配置共 63 个角度值最大差低于 0.000001°，27 个跨侧判断一致。微小数值差异来自零扰动处直接复用名义解。
