# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
calendar versions (`YYYY.MM.DD`) for the Windows demo packages and semantic
versions for the source tree.

## [0.1.0] — 2026-12-07

First public source release. It publishes the same build that the Windows
showcase package ships, without the internal research bench.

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
- `scripts/check_sensitive.py`, a pre-commit style scan for internal project
  vocabulary.
- English and Chinese README, technical docs under `docs/`, and six figures
  extracted from the case study.

### Not included

- The research bench for bump ladders, cylinder normals, blank false-alarm runs
  and data packages. Results of those experiments are documented in
  `docs/case-study.md` and `docs/accuracy.md`, but the code is not part of this
  repository.

### Known limitations

- Flatness is relative to a fitted plane; absolute acceptance needs an external
  reference instrument.
- The fixed stereo rig cannot see the back side of large-curvature parts.
- Continuous acquisition cadence (1.5–2.0 s per part) is an estimate and has not
  been validated with an endurance run.
