# Gemini 336L 双视角平整度检测

[![CI](https://github.com/HMS-ming/gemini336l-flatness-showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/HMS-ming/gemini336l-flatness-showcase/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

[English](README.md) | **简体中文**

两台 Orbbec Gemini 336L 深度相机，一条标定链，一个融合面。工作台把一对深度帧变成有符号的平整度偏差图、覆盖率图、最差剖面曲线，以及一份把整体统计与局部超差分开报的三规则判定。

它只回答一个问题，而且要求用实测回答：**多加一个视角，在难测表面上究竟买到了什么？** 在黑色高光亚克力板上，答案是评价区覆盖率高 6 个百分点、峰谷值下降 44.6%；在标准漫反射平面（配合空白基线扣除）上，Φ30 mm 微凸起检出限从 1 mm 推进到 0.5 mm。

![双视角形貌与最差剖面](assets/fig4-topography-and-profiles.png)

*上：正面高光，容差 ±1.0 mm。下：反面哑光，容差 ±0.5 mm。从左到右依次为相对拟合面的形貌、相对可复用空台面基线的高度、以及三规则判定下的最差剖面。*

> **本仓库的范围。** 收录的是**对外展示版**：双机标定、基线复用、板面检测、导出与浏览器界面。凸起梯度、圆柱法向、空白误报对照与数据包工具链不在其中。下文引用的结果来自同一台架上的真实样件实验；本仓库可复现的是板面检测这一条路径。

## 实测结果

下表中的全部数字均来自真机、真实样件。

| 指标 | 单视角（V1） | 双视角 |
|---|---|---|
| 标定留出验证，3 个姿态 | 位置 0.355 mm，旋转 0.086° | — |
| 400 mm 正入射噪声模型 | 0.320 mm | 0.346 mm（两机相差 0.026 mm） |
| 黑色高光亚克力，评价区覆盖 | 94.0% | **100%** |
| 黑色高光亚克力，PV | 4.50 mm | **2.49 mm（−44.6%）** |
| 同一测点，虚假尖峰 | +1.52 mm | **+0.08 mm** |
| Φ80 mm 圆柱，补盲侧法向 P95 | 10.31°（覆盖 79.5%） | **3.13°（100%）** |
| Φ80 mm 圆柱，整区法向 P95 | 12.69°（覆盖 84.2%） | **10.05°（94.4%）** |
| Φ30 mm 凸台，0.5 mm 档检出（标准漫反射平面，基线扣除） | 0/6 | **6/6** |
| 双视角数值计算，约 1,200 格 | 176.0 ms | 426.8 ms（纯 CPU） |

同一块板的四次采集（高光自动框、高光固定框、高光同位复测、哑光翻面）PV 降幅为 38.0%–44.6%；其中同位复测的峰谷值由 4.12 mm 降到 2.39 mm，超容差占比由 7.6% 降到 0.8%。

![黑色高光亚克力板工况与侧边翘曲实拍](assets/fig3-black-acrylic-plate.png)

*内置演示样件实拍：正面高光镜面（左）、反面哑光翻面对照（中）及侧边悬空起翘微距物证（右）。*

## 这不是什么

- **不是绝对计量。** 平整度相对拟合面给出；代码里没有把拟合面标成 `calibrated` 的入口，导出文件也如实写明。
- **不是认证仪器。** 它用于板面形貌初筛与覆盖检查。绝对尺寸验收必须与独立参考仪器对比。
- **不是单相机技巧。** 上述增益来自经过标定的刚性双机与逆方差融合，单机或未标定的双机复现不出来。
- **不是机器人控制器。** 它输出几何量，不输出运动。

## 两种运行方式

### 一、Windows 便携演示（无需相机）

从 [Releases](https://github.com/HMS-ming/gemini336l-flatness-showcase/releases/download/v0.1.0/Gemini336L-Flatness-Showcase_Windows-x64.zip) 下载 `Gemini336L-Flatness-Showcase_Windows-x64.zip`（131 MB，内置 Python 3.12 运行时与 Orbbec SDK），**完整解压**后双击 `01_启动平整度检测演示系统.cmd`。浏览器会打开内置面板，含两组真实采集：黑色亚克力高光正面（±1.0 mm）与哑光反面（±0.5 mm）。可重新框选评价区、修改容差或标称板厚，系统在本地重新完成双视角逆方差融合并重绘 2D/3D 图。

### 二、从源码运行

```bash
git clone https://github.com/HMS-ming/gemini336l-flatness-showcase.git
cd gemini336l-flatness-showcase
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps

python scripts/calibration_web.py --open      # http://127.0.0.1:8768/
```

网页界面由标准库 HTTP 服务提供，静态文件在 `scripts/calibration_workbench/ui/`，没有 Web 框架依赖，也没有构建步骤。

不接相机也想看那两组示例时，直接下载 [demo-data-v1.zip (v0.1.0 Release)](https://github.com/HMS-ming/gemini336l-flatness-showcase/releases/download/v0.1.0/demo-data-v1.zip) 并解压到仓库根目录（生成 `data/`）：

```bash
unzip demo-data-v1.zip -d .        # 生成 data/flatness_demo/<会话>/
```

接真机需要额外安装 `pyorbbecsdk2`：

```bash
pip install -r requirements-camera.txt

python scripts/capture_gemini.py --list
# 工作台默认及内置示例档位：848x480 @ 30 fps, --depth-unit 1.0
# 如需高分辨率亚毫米采流，可使用：
python scripts/capture_gemini.py --serial <SERIAL> --frames 30 --warmup 15 \
    --width 1280 --height 800 --fps 30 --depth-unit 0.2 \
    --acq-id 20261207_DESK_P1_V1_01 --note "摆位/距离/光照"
python scripts/calibrate_intrinsics.py --help
```

## 界面

![开始标定前的工作台](assets/screenshot-workbench.jpg)

*开始标定前的工作台：主/辅相机角色、四步验收进度（彩色外参、深度尺度复核、平板对齐复核、本轮验收）、右侧逐步向导（说明该放什么、每个门槛是多少），以及两路实时预览位。内置示例在下一个面板里打开。*

![内置示例的平整度面板](assets/screenshot-flatness.jpg)

*内置示例的平整度面板：步骤 1 建立空台面基线，步骤 2 列出两组示例样件，展示 PV 2.39 mm、覆盖率 100.0%、三规则拆分与 2D/3D 图。改动评价框、容差或标称板厚后，双视角融合会在本地重新计算。*

## 数据链路

```
两路 RGB-D 流（硬件时间戳、按档位取内参、预热完成）
        │
        ▼
  双机外参 + 深度尺度 + 多姿态对齐          ← 留出姿态验证
        │
        ▼
  反投影到台架系（无效深度直接剔除，不插值）
        │
        ├─► 可复用空台面基线：拟合参考面
        │
        ├─► 评价区：自动主体框选或固定框
        │        │  落到 5 mm 网格 → 逐格中值高度
        │        │  按 n / σ² 加权
        │        ▼
        │   双视角融合 → h_base_mm（相对基线）与 d_flat_mm（相对拟合面）
        │
        ▼
  2D/3D 图 · 最差剖面 · 三规则判定 · grid.csv · report.json
```

### 你会拿到什么

| 产物 | 内容 |
|---|---|
| `2d.png` | 偏差热力图、相对基线高度图、最差剖面曲线 |
| `3d.png` | 融合后的三维形貌 |
| `grid.csv` | 逐格明细：`view, u_mm, v_mm, h_base_mm, d_flat_mm, valid`，`primary` 与 `dual` 各一套 |
| `report.json` | 框选、步长、容差、标称厚度、双视角指标与三规则结果 |
| `V1_color.jpg` | 主视角彩色预览，用于回查现场 |

缺测格写 `NA`，不写 `0`、`-1` 或空串，并且仍留在覆盖率分母里。因为 `grid.csv` 同时含两套视角结果，单/双视角配对对照只需跑一次。

### 三规则判定

一个全局统计量会让大片平直区把局部翘曲藏起来。系统分开报三条规则，且从不合并：

| 规则 | 回答的问题 |
|---|---|
| 整体 | 剖面 P95 是否在容差内 |
| 平均 | 平均绝对偏差是否在容差内 |
| 20 mm 分段 | 有没有任何一个局部窗口超差 |

在高光同位复测（±1.0 mm）上，这套规则给出了教科书式的分歧：整体 P95 为 0.966 mm，通过；平均绝对偏差 0.368 mm，通过；最差 20 mm 分段 P95 为 1.268 mm，超差。也就是说，所有全局指标都健康，但板件局部超出容差。

## 运行环境

已验证基线。跨版本混装前先跑一遍自检，不要凭经验升级。

| 项目 | 已验证状态 |
|---|---|
| 相机 | 2 × Orbbec Gemini 336L，USB 3.x，彩色 + 深度 |
| 深度档位 | 工作台默认及本文实测数据：`848×480 @ 30 fps`，`1.0 mm` 深度单位（`capture_gemini.py` 另支持 `1280×800 @ 30 fps`，`0.2 mm` 亚毫米档位） |
| Orbbec SDK | SDK 2.9.3，PyPI 包 `pyorbbecsdk2` 2.1.2（导入名 `pyorbbecsdk`） |
| 主机 | Windows 10/11 x64，Intel Core Ultra 9 275HX（下文耗时来源） |
| Python | 3.12 |
| 依赖 | NumPy、pandas、OpenCV、matplotlib、Pillow、pypdf、pypdfium2；取流另需 `pyorbbecsdk2` |
| 标定板 | 10×7、25 mm/格，A4 与 A3 双面 |

同一台主机上的耗时参考：双视角数值处理约 0.43 s（约 1,200 格），采后含出图约 1.3–1.5 s。瓶颈在采集侧：每台预热 20 s，两台合计约 53 s。

## 仓库结构

根目录文件：`LICENSE`（Apache-2.0）、`NOTICE`（第三方与 Orbbec SDK 条款）、`CONTRIBUTING.md`、`SECURITY.md`、`CHANGELOG.md`、`CITATION.cff`、`pyproject.toml`、`requirements.txt`、`requirements-camera.txt`，以及含 CI 与 issue 模板的 `.github/`。

```
scripts/
  calibration_web.py           工作台入口
  calibrate_intrinsics.py      棋盘、外参、深度尺度、对齐检查
  capture_gemini.py            Gemini 336L 取流（含预热与帧栈）
  portable_check.py            便携包运行环境自检
  calibration_workbench/
    server.py                  HTTP 路由与静态文件服务
    session.py                 会话、标定轮次、历史记录
    cameras.py                 Orbbec 设备发现与取流
    depth_worker.py            受监督的取流子进程
    depth_preview.py           预览渲染与选区有效性
    flatness_demo.py           基线、网格化、融合、三规则、导出
    geometry.py                变换、平面拟合、投影工具
    alignment.py               平板对齐与特征姿态
    board_import.py            标定板导入（PDF / 图片 / JSON）
    plate_region.py            板面与尺度区域自动检测
    plate_tags.py              印刷 A/B 码检测
    ui/                        浏览器界面（无框架、无构建）
  portable_showcase/           Windows 包的启动脚本与说明
src/sfa/                       测量库
  camera.py                    刚体变换、内参、反投影
  surface.py                   参考面、平面拟合、有符号距离
  neighbors.py                 半径邻域检索、体素下采样
  noise.py                     σ_z(z, θ) 噪声模型与重复性
  fusion.py                    点云逆方差融合工具
  metrics.py                   重复性、检出限、分层、配对检验
  figures.py                   绘图工具与统一风格
  schema.py                    表定义、NA 约定、校验
  results.py                   结果结构与误差分解
  config.py                    冻结口径与运行配置
  orbbec.py                    惰性加载 SDK 的取流适配
tests/                         单元与回归测试
docs/                          原理、采集流程、精度、案例、避坑
assets/                        图表与界面截图；assets/doc/ 是供外部文档嵌入的压缩副本
```

## 文档

技术文档为中文正文，每篇开头附英文摘要。

| 文档 | 内容 |
|---|---|
| [采集流程与字段规范](docs/measurement-protocol.md) | 四步工作流、标定门限、采集纪律、导出字段 |
| [技术原理](docs/architecture.md) | 投影、基线参考面、网格化、融合、三规则、标定链 |
| [精度与口径](docs/accuracy.md) | 指标定义、标定留出、噪声模型、检出限 |
| [应用案例](docs/case-study.md) | 黑色高光板、圆柱补盲、Φ30 mm 凸台 |
| [避坑指南](docs/troubleshooting.md) | 按现象索引：内参漂移、时间戳、预热、SDK 冲突 |

## 适用边界

| 维度 | 实测表现 | 应用条件 |
|---|---|---|
| 固定双机自遮挡 | 圆柱背侧仅单视角可见（覆盖 88.9%，法向 15.20°） | 固定机位覆盖可见区域；全周向需多视点 |
| 参考基准与真值 | 证据来自标定留出、已知尺寸样件与翻面实测 | 用于相对平整度与缺陷初筛；绝对验收需独立量具 |
| 材料与支撑 | 高光与哑光翻面对照，中位高度相差约 0.60 mm | 换材质或工装时重做对照 |
| 预热与节拍 | 双机冷启 52.7 s，数值计算 0.43 s | 常驻流节拍估算 1.5–2.0 s/件，需连续实采核验 |

## 许可与第三方

本仓库代码按 `LICENSE` 声明的许可发布。Orbbec SDK 与 `pyorbbecsdk2` 属于 Orbbec 自有产品，按 Orbbec 的条款分发，**不**受本仓库许可覆盖，需自行安装。完整清单见 `NOTICE`。

本工作的硬件由 Orbbec 提供。测量方法、实现与结论由作者独立完成。
