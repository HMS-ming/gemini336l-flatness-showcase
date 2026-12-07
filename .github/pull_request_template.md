## What this changes

<!-- One or two sentences. Link the issue if there is one. -->

## Why

<!-- The measurement or the failure that motivates it. -->

## Checks

- [ ] `python scripts/check_sensitive.py` passes
- [ ] `python -m unittest discover -s tests -p "test_*.py"` passes
- [ ] Docs updated if a field, default or metric definition changed
- [ ] No captured data, `*.rrd` files or `data/` content added

## Effect on results

<!-- If numbers change, say which ones and why. Write "none" otherwise. -->
