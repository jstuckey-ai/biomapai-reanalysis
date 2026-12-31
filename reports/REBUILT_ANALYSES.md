# Rebuilt analyses

These scripts were written after the original manuscript. They cover four public datasets that
had no code in this repository, and add permutation tests that shuffle labels between people.
Run them from the repository root.

| Script | Produces | Time on 2 cores |
|---|---|---|
| `gse130353_specificity.py` | `results/gse130353_results.csv` | about 13 min |
| `split_tests.py` (exercise, twins, fibromyalgia) | `results/split_tests_geo.csv` | about 8 min |
| `biomapai_checks.py` (layer tests, age and sex, combined model) | `results/biomapai_checks.csv` | about 9 min |

`mecfs_common.py` holds the shared code. Each script downloads its own data.

Known differences from the original draft: gradient boosting is off by default in `split_tests.py`
because it takes hours on full arrays, and the exercise study uses expressed transcripts only.
