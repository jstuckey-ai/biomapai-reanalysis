# Rebuilt analyses

These scripts were written after the original manuscript. They cover four public datasets that
had no code in this repository, and add permutation tests that shuffle labels between people.
Run them from the repository root.

| Script | Produces | Time on 2 cores |
|---|---|---|
| `gse130353_specificity.py` | `results/gse130353_results.csv` | about 13 min |
| `split_tests.py` (exercise, twins, fibromyalgia) | `results/split_tests_geo.csv` | about 8 min |
| `biomapai_checks.py` (layer tests, age and sex, combined model) | `results/biomapai_checks.csv` | about 9 min |
| `biomapai_network_rerun.py` (BioMapAI's network, ten-fold, and combined-model feature selection) | `results/biomapai_network_rerun.csv` | about 20 min on 12 cores |
| `biomapai_heldout.py` (BioMapAI's held-out test and exact ten-fold design, repeated) | `results/biomapai_heldout.csv`, `results/biomapai_heldout_draws.csv` | about 1 h on 12 cores |
| `biomapai_shap_check.py` (our feature ranking against the authors' KernelSHAP; the `kernel` step needs the `shap` package, which is not in `requirements.txt`) | `results/biomapai_shap_check.csv` | about 30 min on 12 cores |

`mecfs_common.py` holds the shared code. Each script downloads its own data.

Known differences from the original draft: gradient boosting is off by default in `split_tests.py`
because it takes hours on full arrays, and the exercise study uses expressed transcripts only.

## BioMapAI network rerun

`python biomapai_network_rerun.py run --workers 12`, then `python biomapai_network_rerun.py summary`.

| Comparison | AUC | AUC | Difference (95% interval) |
|---|---|---|---|
| Immune, by sample vs by participant | 0.766 | 0.568 | 0.198 (0.144 to 0.253) |
| Combined, features chosen on all data vs inside each fold | 0.803 | 0.658 | 0.145 (0.106 to 0.187) |

Expected gradients stand in for the authors' KernelSHAP. The run recovered 64 to 71 of their 154
combined-model features.
