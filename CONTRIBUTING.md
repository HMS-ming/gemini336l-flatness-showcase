# Contributing

Thanks for looking at this project. It is a measurement tool, so correctness and
reproducibility matter more than feature count.

## Before you start

- Read `docs/architecture.md` for the data path and `docs/accuracy.md` for what
  each metric means. Changes that alter a metric definition need a doc change in
  the same pull request.
- The code ships in two parts: the `sfa` library in `src/sfa/` and the browser
  workbench in `scripts/`. The workbench is the only supported entry point;
  please keep it runnable with `python scripts/calibration_web.py --open`.

## Local checks

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/check_sensitive.py
python -m unittest discover -s tests -p "test_*.py"
```

All three must pass before a pull request. The test suite does not need a
camera; anything that does needs a fake in `tests/`, not a hardware dependency
in CI.

## Pull requests

- Keep one logical change per pull request.
- Do not reformat unrelated code, and do not rename public fields. Names such as
  `h_base_mm`, `d_flat_mm`, `valid` and the three rule keys are part of the
  export contract.
- If you touch the export, update `docs/measurement-protocol.md` §4 and say so in
  the description.
- If you change a threshold or a default, explain the measurement that justifies
  it. "It looked better" is not enough for a metrology tool.

## Reporting accuracy issues

Use the accuracy issue template. Include:

- the exact command line and the parameters used;
- camera serials, depth profile, firmware and SDK version;
- what you measured, with the reference instrument and its uncertainty;
- the deviation map or `grid.csv` that shows the problem.

Issues without reproducible numbers will be closed with a request for evidence.

## Code style

- Python 3.10+, standard library plus the dependencies in `requirements.txt`.
- No SciPy, Open3D or scikit-learn. The measurement core is deliberately NumPy
  only, so it reproduces on a plain laptop.
- Comments and docstrings in Chinese are fine; user-facing strings follow the
  language of the surrounding file.
