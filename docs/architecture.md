# 技术原理

> **Abstract.** How the showcase build turns two depth frames into a flatness verdict: depth to point cloud, a reusable baseline plane, grid binning with per-cell medians, view fusion weighted by 1/σ², the three-rule verdict, and why the reference plane is always labelled as fitted. This page describes the code that is actually shipped in this repository.

本文按数据流顺序解释每一段在做什么、为什么这么做、以及代码在哪里。代码里统一用毫米，导出时保留毫米并在字段名里标 `_mm`。

---

## 1 取流

Gemini 336L 通过 `pyorbbecsdk2` 取流，不是普通 `cv2.VideoCapture`。这样做的原因有三个，都是实测踩出来的：

- 需要**当前彩色/深度档位的真实内参**，而不是某档缓存下来的值；
- 需要**硬件时间戳**，而不是主机调度时间；
- 需要稳定的格式协商，避免静默退化到 MJPEG 增加解码开销。

取流在独立进程中进行（`depth_worker.py`），由超时看门狗监督，原因是单段连续取流时间过长会卡死在 `wait_for_frames`。

相关代码：[scripts/calibration_workbench/cameras.py](../scripts/calibration_workbench/cameras.py)、[depth_worker.py](../scripts/calibration_workbench/depth_worker.py)、[depth_preview.py](../scripts/calibration_workbench/depth_preview.py)、[src/sfa/orbbec.py](../src/sfa/orbbec.py)。

---

## 2 从像素到三维点

深度图与彩色图共用针孔模型：

$$
u = f_x \frac{X}{Z} + c_x, \qquad v = f_y \frac{Y}{Z} + c_y
$$

反投影即其逆：

$$
X = \frac{u - c_x}{f_x} Z, \qquad Y = \frac{v - c_y}{f_y} Z, \qquad Z = d(u, v)
$$

**内参必须按档位现取。** 同一台相机在 640×400 与 848×480 两档下，`fx` 分别为 314.827 与 417.147，相差 32%；全 10 种深度分辨率的 `fx` 从 209.6 到 629.7，差约 3 倍。写死某档内参，换档后所有点会按比例缩放，在偏差图上表现为“整块板变平或变鼓”，极易被误读成样件问题。

单点深度还带一个量化项。格内噪声按

$$
\sigma = \sqrt{\sigma_{\text{rand}}^2 + \frac{s^2}{12}}
$$

计算，其中 $s$ 为深度量化步长（例如 0.2 mm/单位），$\sigma_{\text{rand}}$ 来自多帧栈的随机波动。这个 $\sigma$ 是后面融合权重的唯一依据。

相关代码：[src/sfa/camera.py](../src/sfa/camera.py)、[flatness_demo.py](../scripts/calibration_workbench/flatness_demo.py) 的 `_load_depth_cloud`。

---

## 3 参考面：为什么永远标“拟合”

平整度必须相对某个面来谈。两种定义不能混用：

| 参考面 | 含义 | 风险 |
|---|---|---|
| 已标定的理想平面（光学平台、大理石台） | 绝对平整度 | 平台自身平面度必须优于目标精度 |
| 最小二乘拟合平面 | 相对拟合面的偏差 | 会吸收整体倾斜与弯曲，可能把“板本身不平”判为合格 |

展示版的基线是**空台面拟合面**：把待测件移开，对空台面点云做最小二乘拟合，得到法向 `normal` 与中心 `center_mm`，存成 `ReferenceSurface(mode="fitted")`。后续所有高度都相对这个基线。

代码不提供把拟合面标成 `calibrated` 的入口，导出与报告一律写“相对拟合面”。原因不是措辞洁癖：拟合面会把弓形、翘曲这类低频形变当作“参考”，残余量随之变小，同一块板用两种参考面算出的 PV 可能差一个量级。

相关代码：[src/sfa/surface.py](../src/sfa/surface.py) 的 `ReferenceSurface`、[flatness_demo.py](../scripts/calibration_workbench/flatness_demo.py) 的 `fit_baseline_plane`。

---

## 4 网格化与逐格中值

点云不直接做统计，而是先落到一张固定网格上。网格由框选区的物理尺寸与步长（默认 5 mm）决定：

```
nu = floor((u_max - u_min) / step),   nv = floor((v_max - v_min) / step)
```

每个格子取落在其内所有点的**中值高度**，而不是均值。这一步是整套统计抗噪的关键：高光表面的失效点往往是成片的孤立跳变，中值能把它们压掉，均值会把它放大成假凸起。

**覆盖率的分母是 `expected` 格数，不是有效格数。**

```
覆盖率 = 有效格数 / 标称格数
```

如果先删掉空格再算覆盖率，覆盖率恒等于 100%，缺测图也就没有意义了。导出时空格写 `NA`，不写 `0`、`-1` 或空串。

相关代码：[flatness_demo.py](../scripts/calibration_workbench/flatness_demo.py) 的 `_grid_view_metrics`、`analyze_specimen`。

---

## 5 双视角融合：按 1/σ² 加权

两个视角在同一格里的可信度不同：距离近、入射角小的一侧噪声小。融合按下式逐格加权：

$$
w_i = \frac{n_i}{\sigma_i^2}, \qquad
h = \frac{\sum_i w_i h_i}{\sum_i w_i}
$$

$n_i$ 是该格内的有效点数，$\sigma_i$ 是该格深度中值的噪声。三种情况分开处理：

| 情况 | 处理 |
|---|---|
| 两视角都有数据 | 逆方差加权 |
| 只有一侧有数据 | 直接取该侧值，不插值 |
| 两侧都没有 | 记 `NA`，计入分母 |

先按视角各自求格内中值、再按权重合成，而不是把两路点云混在一起求中值——混在一起会让点数多的一侧单方面决定结果，等于用采样密度替代了可信度。

简单平均在这里是错的：补盲区只有一侧有数据，平均会把另一侧按 1:1 稀释，等于凭空降低质量。

相关代码：[flatness_demo.py](../scripts/calibration_workbench/flatness_demo.py) 的 `_grid_view_metrics`。

---

## 6 平整度、形貌与三规则

同一张网格给出两个量：

| 量 | 定义 | 用途 |
|---|---|---|
| `h_base_mm` | 相对**基线**的高度 | 板厚/放置高度的直观读数 |
| `d_flat_mm` | 相对**本件拟合面**的偏差 | 平整度，PV/P95 都基于它 |

两者不能混用。`h_base` 里有整体倾斜与放置姿态，`d_flat` 才是“这块板平不平”。

三规则在自动选取的最差剖面上逐条评估：

| 规则 | 统计量 | 回答 |
|---|---|---|
| 整体 | 剖面 P95 | 整体是否在容差内 |
| 平均 | 平均绝对偏差 | 平均而言是否在容差内 |
| 分段 | 20 mm 滑动窗口内 P95 的最大值 | 有没有局部窗口超差 |

分段长度写死在 `SEGMENT_MM = 20.0`。之所以要分段，是因为大片平直区会把局部翘曲平均掉。实测中的典型分歧（黑色高光板同位复测，容差 ±1.0 mm）：

- 整体 P95 = 0.966 mm，通过；
- 平均绝对偏差 = 0.368 mm，通过；
- 最差 20 mm 分段 P95 = 1.268 mm，超差。

两过一不过，判局部超差。只报整体，这块板会被放行。

相关代码：[flatness_demo.py](../scripts/calibration_workbench/flatness_demo.py) 的 `_evaluate_three_rules_1d`。

---

## 7 输出物

每次检测在样件目录下写五件东西：

| 文件 | 内容 |
|---|---|
| `2d.png` | 偏差热力图 + 相对基线高度图 + 最差剖面曲线 |
| `3d.png` | 双视角融合后的三维形貌 |
| `grid.csv` | 逐格明细：`view, u_mm, v_mm, h_base_mm, d_flat_mm, valid` |
| `report.json` | 框选、步长、容差、标称厚度、双视角指标与三规则结果 |
| `V1_color.jpg` | 主视角彩色预览，用于回查现场 |

`grid.csv` 里 `view` 取 `primary` 或 `dual`，因此同一个文件同时包含单视角与双视角两套结果——配对对照不需要跑两次。

相关代码：[flatness_demo.py](../scripts/calibration_workbench/flatness_demo.py) 的 `_write_specimen_outputs`。

---

## 8 标定链

标定分三步，每步都有明确的通过条件：

1. **棋盘外参**：10×7、25 mm/格，前 7 对求解、后 3 对留出。留出残差必须 ≤ 2 mm / ≤ 0.5°。
2. **深度尺度复核**：板面平行沿法向移动已量具确认的距离（50–500 mm），两台误差各 ≤ 0.5%。
3. **多姿态平板对齐**：换哑光平板，取多个姿态做点云对齐，P95 ≤ 2 mm、重叠率 ≥ 50%。

对齐失败时，界面会给出一组固定平移量的候选修正，但它必须由三个独立姿态都合格才能采用；原轮次保留在历史里，不覆盖。

相关代码：[scripts/calibrate_intrinsics.py](../scripts/calibrate_intrinsics.py)、[alignment.py](../scripts/calibration_workbench/alignment.py)、[board_import.py](../scripts/calibration_workbench/board_import.py)、[plate_region.py](../scripts/calibration_workbench/plate_region.py)、[plate_tags.py](../scripts/calibration_workbench/plate_tags.py)。

---

## 9 为什么没有逐点法向表

库里有 `surface.py` 与 `metrics.py`，能算逐点法向与不确定度；展示版不导出它们，只导出网格。

原因是展示版的判据是平整度，不是法向精度：法向表的价值在曲面引导（圆柱、机械臂贴合），那属于另一条实验链。把逐点表塞进一个板面检测的演示里，只会让导出变复杂而没有对应结论。

这条边界在[适用边界](../README.zh-CN.md#适用边界)里写明：圆柱法向的实测结论来自同一台架的完整实验，不在本仓库的导出能力里。

---

## 10 相关实现与资料

- Orbbec SDK 2.x Python 绑定（`pyorbbecsdk2`）与 Gemini 336L 产品资料
- OpenCV 标定：`calibrateCamera` / `stereoCalibrate` / 棋盘角点检测
- 逆方差加权与不确定度传播的标准结论（第 5 节）
- 代码内每个模块的文档字符串标注了它对应的口径来源，改动前先读模块头部
