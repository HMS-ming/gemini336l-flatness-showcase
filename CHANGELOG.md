# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
calendar versions (`YYYY.MM.DD`) for the Windows demo packages and semantic
versions for the source tree.

## [0.1.0] — 2026-12-07

First public source release. It publishes the same build that the Windows
showcase package ships.

### Added

- Stereo calibration chain: chessboard extrinsics with hold-out poses, depth
  scale check, multi-pose plate alignment, and a printed-tag based auto region.
- Reusable empty-stage baseline and a 5 mm evaluation grid with per-cell median
  heights.
- Dual-view fusion weighted by `n / σ²`, with `primary` and `dual` results in a
  single `grid.csv`.
- Three-rule verdict (overall P95, mean absolute deviation, worst 20 mm segment)
  evaluated on the automatically selected worst section.
- Browser workbench served by the Python standard library, with live preview,
  board import, calibration history and plate inspection.
- English and Chinese README, technical docs under `docs/`, and six figures
  extracted from the case study.
- Two interface screenshots in `assets/`, plus lighter copies in `assets/doc/`
  for documents that embed them.
- Release assets: a Windows x64 portable package with an embedded Python runtime
  and the Orbbec SDK, and the `demo-data-v1.zip` sample archive.

### Fixed

- `demo-data-v1.zip` was rebuilt after the first upload: the specimen folders
  were missing `2d.png`, `3d.png`, `grid.csv` and `report.json`, and the archive
  now extracts to `data/` at the repository root instead of a staging folder.

### Not included

- Bump ladders, cylinder normals, blank false-alarm runs and data-package
  tooling. Results of those experiments are documented in
  `docs/case-study.md` and `docs/accuracy.md`, but the code is not part of this
  repository.

### Known limitations

- Flatness is relative to a fitted plane; absolute acceptance needs an external
  reference instrument.
- The fixed stereo rig cannot see the back side of large-curvature parts.
- Continuous acquisition cadence (1.5–2.0 s per part) is an estimate and has not
  been validated with an endurance run.
