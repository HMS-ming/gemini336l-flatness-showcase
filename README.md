# Gemini 336L Dual-View Flatness Inspection

[![CI](https://github.com/HMS-ming/gemini336l-flatness-showcase/actions/workflows/ci.yml/badge.svg)](https://github.com/HMS-ming/gemini336l-flatness-showcase/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

Two Orbbec Gemini 336L depth cameras, one calibration chain, one fused surface. The workbench turns a pair of depth frames into a signed flatness deviation map, a coverage map, a worst-section profile and a three-rule verdict that separates global statistics from local out-of-tolerance segments.

It was built to answer a narrow question with measurements rather than intuition: **what does a second viewpoint actually buy you on hard-to-measure surfaces?** On black glossy acrylic, it adds 6 percentage points of coverage and cuts peak-to-valley by 44.6%; on a standard diffuse plane with blank baseline subtraction, it moves the Φ30 mm bump detection limit from 1 mm to 0.5 mm.

![Dual-view topography and worst-section profiles](assets/fig4-topography-and-profiles.png)

*Top: glossy front face at ±1.0 mm tolerance. Bottom: matte back face at ±0.5 mm. Left to right: topography relative to the fitted plane, height relative to the reusable empty-stage baseline, and the worst section under the three-rule verdict.*

> **Scope.** This repository ships the external showcase build: stereo calibration, baseline reuse, plate inspection, export and the browser UI. Bump ladders, cylinder normals, blank false-alarm runs and the data-package tooling are not included. The results quoted below were measured on real specimens on the same bench; what you can reproduce here is the plate-inspection path.

## Measured results

All numbers below were measured on the hardware described under [Environment](#environment), on real specimens.

| Metric | Single view (V1) | Dual view |
|---|---|---|
| Calibration hold-out, 3 poses | 0.355 mm position, 0.086° rotation | — |
| Noise model at 400 mm, normal incidence | 0.320 mm | 0.346 mm (0.026 mm apart) |
| Black glossy acrylic, evaluation coverage | 94.0% | **100%** |
| Black glossy acrylic, PV | 4.50 mm | **2.49 mm (−44.6%)** |
| Same point, spurious peak | +1.52 mm | **+0.08 mm** |
| Φ80 mm cylinder, blind side, normal P95 | 10.31° (79.5% coverage) | **3.13° (100%)** |
| Φ80 mm cylinder, whole ROI, normal P95 | 12.69° (84.2% coverage) | **10.05° (94.4%)** |
| Φ30 mm bump, 0.5 mm step (diffuse plane, blank-subtracted) | 0/6 | **6/6** |
| Dual-view numeric pass, ~1,200 cells | 176.0 ms | 426.8 ms (CPU only) |

Four acquisitions of the same plate (glossy auto-box, glossy fixed-box, glossy repeat, matte flipped) gave PV reductions of 38.0%–44.6%, with the peak-to-valley of the repeat pair going from 4.12 mm to 2.39 mm and the share of cells outside tolerance from 7.6% to 0.8%.

![Black glossy acrylic test setup and edge warp](assets/fig3-black-acrylic-plate.png)

*Test specimen used in the built-in showcase: glossy black front (left), matte back flip control (center), and physical edge warp close-up (right).*

## What this is not

- **Not absolute metrology.** Flatness is reported relative to a fitted plane. The code has no entry point that labels a fitted plane as calibrated, and the export says so.
- **Not a certified instrument.** It is a prototype for early screening, coverage checks and normal-direction trials. Absolute dimensional acceptance needs an independent reference instrument.
- **Not a single-camera trick.** The gains above come from a calibrated rigid pair with inverse-variance fusion. One camera, or two uncalibrated cameras, will not reproduce them.
- **Not a robot controller.** It produces geometry, not motion.

## Two ways to run it

### 1. Portable Windows demo (no camera needed)

Download [`Gemini336L-Flatness-Showcase_Windows-x64.zip`](https://github.com/HMS-ming/gemini336l-flatness-showcase/releases/download/v0.1.0/Gemini336L-Flatness-Showcase_Windows-x64.zip) (131 MB, embedded Python 3.12 runtime and Orbbec SDK), extract it fully, and double-click `01_启动平整度检测演示系统.cmd`. The browser opens on a built-in panel with two real acquisitions: a glossy front face at ±1.0 mm and a matte back face at ±0.5 mm. Redraw the evaluation region, change the tolerance or the nominal plate thickness, and the fused 2D/3D maps are recomputed locally.

### 2. From source

```bash
git clone https://github.com/HMS-ming/gemini336l-flatness-showcase.git
cd gemini336l-flatness-showcase
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps

python scripts/calibration_web.py --open      # http://127.0.0.1:8768/
```

The web UI is served from `scripts/calibration_workbench/ui/` by a standard-library HTTP server; there is no web framework dependency.

To see the two built-in examples without a camera, download [demo-data-v1.zip (v0.1.0 release)](https://github.com/HMS-ming/gemini336l-flatness-showcase/releases/download/v0.1.0/demo-data-v1.zip) and unpack it into the repository root (`data/`):

```bash
unzip demo-data-v1.zip -d .        # creates data/flatness_demo/<session>/
```

Connecting real cameras adds `pyorbbecsdk2`:

```bash
pip install -r requirements-camera.txt

python scripts/capture_gemini.py --list
# Workbench default & demo data profile: 848x480 @ 30 fps, --depth-unit 1.0
# Optional high-resolution submillimetre profile:
python scripts/capture_gemini.py --serial <SERIAL> --frames 30 --warmup 15 \
    --width 1280 --height 800 --fps 30 --depth-unit 0.2 \
    --acq-id 20261207_DESK_P1_V1_01 --note "distance / lighting"
python scripts/calibrate_intrinsics.py --help
```

## Interface

![Workbench before a session starts](assets/screenshot-workbench.jpg)

*Workbench view before a session starts: camera roles, the four acceptance steps (colour extrinsics, depth scale, plate alignment, verdict), the guide column that states what to put in front of the cameras and what each limit is, and the two live previews. The built-in examples open in the flatness panel shown next.*

![Flatness panel on the built-in example](assets/screenshot-flatness.jpg)

*Flatness panel on the built-in example. Step 1 fixes the empty-stage baseline; step 2 lists both specimens and shows PV 2.39 mm, 100.0% coverage, the three-rule split and the 2D/3D maps. Changing the evaluation box, the tolerance or the nominal thickness recomputes the fusion locally.*

## Pipeline

```
two RGB-D streams (hardware timestamps, per-profile intrinsics, warm-up)
        │
        ▼
  stereo extrinsics + depth scale + multi-pose alignment   ← hold-out validated
        │
        ▼
  back-projection to the bench frame (invalid depth dropped, not interpolated)
        │
        ├─► reusable empty-stage baseline: fitted reference plane
        │
        ├─► evaluation region: auto foreground box or fixed box
        │        │  bin into a 5 mm grid → per-cell median height
        │        │  weight each cell by n / σ²
        │        ▼
        │   dual-view fusion → h_base_mm (vs baseline) and d_flat_mm (vs fitted plane)
        │
        ▼
  2D/3D maps · worst-section profile · three-rule verdict · grid.csv · report.json
```

### What you get

| Output | Contents |
|---|---|
| `2d.png` | Deviation heat map, height map relative to baseline, worst-section profile |
| `3d.png` | Fused 3D topography |
| `grid.csv` | Per cell: `view, u_mm, v_mm, h_base_mm, d_flat_mm, valid` — one set for `primary`, one for `dual` |
| `report.json` | Box, step, tolerance, nominal thickness, metrics for both views, three-rule results |
| `V1_color.jpg` | Colour preview for on-site backtracking |

Missing cells are written as `NA`, never `0`, `-1` or an empty string, and they stay in the coverage denominator. Because `grid.csv` carries both views, a single/dual paired comparison needs only one run.

### Three-rule verdict

A single global statistic lets a large flat area hide a local warp. The system reports three rules separately and never averages them:

| Rule | Question it answers |
|---|---|
| Overall | Is the section P95 within tolerance? |
| Mean | Is the average absolute deviation within tolerance? |
| 20 mm segment | Does any local window break tolerance? |

On the glossy repeat acquisition at ±1.0 mm this produced the textbook split: overall P95 0.966 mm passes, mean absolute deviation 0.368 mm passes, worst 20 mm segment P95 1.268 mm fails. The part is locally out of tolerance even though every global number looks healthy.

## Environment

Verified baseline. Do not mix versions across these boundaries without re-running the checks.

| Item | Verified state |
|---|---|
| Camera | 2 × Orbbec Gemini 336L, USB 3.x, colour + depth |
| Depth profile | Workbench default & demo data: `848×480 @ 30 fps, 1.0 mm` depth unit (`1280×800 @ 30 fps, 0.2 mm` supported in `capture_gemini.py` for submillimetre runs) |
| Orbbec SDK | SDK 2.9.3, PyPI `pyorbbecsdk2` 2.1.2 (import `pyorbbecsdk`) |
| Host | Windows 10/11 x64, Intel Core Ultra 9 275HX (timings below) |
| Python | 3.12 |
| Dependencies | NumPy, pandas, OpenCV, matplotlib, Pillow, pypdf, pypdfium2; `pyorbbecsdk2` for capture |
| Calibration board | 10×7, 25 mm squares, A4 and A3 double-sided |

Timing reference on that host: a dual-view numeric pass over ~1,200 cells takes about 0.43 s, and the post-capture work including figures about 1.3–1.5 s. Acquisition dominates: 20 s warm-up per camera, roughly 53 s for both.

## Repository layout

Root files: `LICENSE` (Apache-2.0), `NOTICE` (third-party and Orbbec SDK terms), `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, `CITATION.cff`, `pyproject.toml`, `requirements.txt`, `requirements-camera.txt`, and `.github/` with the CI workflow and issue templates.

```
scripts/
  calibration_web.py           entry point for the local workbench
  calibrate_intrinsics.py      board, extrinsics, depth scale, alignment checks
  capture_gemini.py            Gemini 336L capture with warm-up and frame stacks
  portable_check.py            runtime self-check for the portable package
  calibration_workbench/
    server.py                  HTTP routes and static serving
    session.py                 sessions, calibration runs, history
    cameras.py                 Orbbec device discovery and streaming
    depth_worker.py            supervised acquisition subprocess
    depth_preview.py           preview rendering and ROI validity
    flatness_demo.py           baseline, grid binning, fusion, three rules, export
    geometry.py                transforms, plane fitting, projection helpers
    alignment.py               plate alignment and landmark poses
    board_import.py            calibration board import (PDF, image, JSON)
    plate_region.py            automatic plate/scale region detection
    plate_tags.py              printed A/B tag detection
    ui/                        browser UI (no framework, no build step)
  portable_showcase/           launchers and notes for the Windows package
src/sfa/                       measurement library
  camera.py                    rigid transforms, intrinsics, back-projection
  surface.py                   reference surface, plane fitting, signed distance
  neighbors.py                 radius neighbourhood search, voxel downsampling
  noise.py                     σ_z(z, θ) noise model and repeatability
  fusion.py                    inverse-variance cloud fusion helpers
  metrics.py                   repeatability, detection limit, layers, paired tests
  figures.py                   plotting helpers and shared style
  schema.py                    table definitions, NA convention, validation
  results.py                   result structures and error decomposition
  config.py                    frozen constants and run configuration
  orbbec.py                    lazy SDK capture adapter
tests/                         unit and regression tests
docs/                          architecture, protocol, accuracy, case study, troubleshooting
assets/                        figures and interface screenshots; assets/doc/ holds lighter
                               copies used when embedding them in external documents
```

## Documentation

Technical documents are written in Chinese with an English abstract at the top of each page.

| Document | Contents |
|---|---|
| [Measurement protocol](docs/measurement-protocol.md) | Four-step workflow, calibration gates, acquisition discipline, export fields |
| [Architecture](docs/architecture.md) | Projection, baseline plane, grid binning, fusion, three rules, calibration chain |
| [Accuracy](docs/accuracy.md) | Metric definitions, calibration hold-out, noise model, detection limit |
| [Case study](docs/case-study.md) | Black glossy acrylic, cylinder blind side, Φ30 mm bump |
| [Troubleshooting](docs/troubleshooting.md) | Symptom-indexed: intrinsics drift, timestamps, warm-up, SDK conflicts |

## Boundaries

| Dimension | Measured behaviour | Condition |
|---|---|---|
| Fixed stereo self-occlusion | Cylinder back side visible to one camera only (88.9% coverage, 15.20° normal P95) | Fixed rig covers visible regions; full circumference needs more viewpoints |
| Reference and truth | Evidence comes from calibration hold-out, known-size specimens and flip tests | Relative flatness and defect screening; absolute acceptance needs an independent instrument |
| Material and support | Glossy versus matte flip changed median height by about 0.60 mm | Re-do the comparison when material or fixturing changes |
| Warm-up and cadence | Cold start 52.7 s for two cameras, numeric pass 0.43 s | Continuous streaming estimated at 1.5–2.0 s per part; needs an endurance run |

## License and third-party components

Code in this repository is released under the license stated in `LICENSE`. The Orbbec SDK and `pyorbbecsdk2` are separate products under Orbbec's own terms and are **not** covered by this repository's license; you install them yourself. See `NOTICE` for the full list.

Hardware for this work was provided by Orbbec. The measurement method, implementation and conclusions are the authors' own.
