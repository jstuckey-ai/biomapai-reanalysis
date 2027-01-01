# Repeat-sample leakage in the BioMapAI ME/CFS classifier

**Date:** 30 December 2026
**Subject:** Xiong et al., *Nature Medicine* 2025 — BioMapAI
**Code analysed:** https://github.com/ohlab/BioMapAI
**Reproduction code:** `biomapai_split_test.py` (this folder)

> Provenance: the gut species, plasma metabolome and gut gene-family folds were produced by
> `biomapai_split_test.py` on an Apple Silicon Mac (TensorFlow 2.22). The immune and clinical-lab
> folds were produced earlier by an equivalent implementation of the same pipeline run on Linux,
> and their per-fold rows were transcribed into this folder; their `n_subj_test` column is empty
> as a result. The resume key now includes the layer, so re-running `--layer immune` against the
> existing file would skip every fold; to regenerate from scratch pass a new output path, e.g.
> `--layer immune --out split_test_immune_rerun.csv`.

> **Superseded in part.** This report describes the first, five-fold run. A later ten-fold run
> (`biomapai_network_rerun.py`) puts the immune layer at 0.568 [0.511, 0.628] by participant, and
> logistic regression gives 0.655 (p = 0.002), so the statement below that the immune layer is
> indistinguishable from chance no longer holds. See [REBUILT_ANALYSES.md](REBUILT_ANALYSES.md).

## Summary

BioMapAI's cross-validation splits folds over **samples**, not **participants**. The
cohort contributes repeat samples from the same people across timepoints, so a
participant's samples can sit on both sides of a split. Re-running the authors'
own network on their own published inputs, correcting only the split, reduces
classification performance on every omics layer.

The effect is modest for four layers and severe for one. Immune profiling loses
0.222 AUC and is no longer distinguishable from chance. The other four lose
0.057–0.083 and retain a clearly real signal.

## Results

Each layer: BioMapAI's architecture, the authors' hyperparameters (500 epochs,
batch 64, Adam 5e-4, L2 8e-3), 3 balanced resamples x 5 folds = 15 folds per scheme.

| Layer | Features | Sample-level AUC [95% CI] | Participant-level AUC [95% CI] | Drop | p (drop) | p (vs chance) |
|---|---|---|---|---|---|---|
| Immune cells | 311 | 0.777 [0.736, 0.817] | 0.554 [0.499, 0.609] | **0.222** | 2.3e-07 | 0.053 |
| Clinical labs | 48 | 0.654 [0.613, 0.695] | 0.571 [0.533, 0.609] | **0.083** | 0.0035 | 0.0012 |
| Gut gene families | 3,959 | 0.734 [0.700, 0.768] | 0.654 [0.623, 0.684] | **0.080** | 0.00085 | 3.7e-08 |
| Gut species | 118 | 0.705 [0.675, 0.734] | 0.629 [0.589, 0.669] | **0.076** | 0.0031 | 7.6e-06 |
| Plasma metabolome | 730 | 0.701 [0.675, 0.728] | 0.644 [0.601, 0.688] | **0.057** | 0.026 | 5.6e-06 |

![Leakage by layer](../figures/leakage_by_layer.png)

Mean AUC under each split scheme, with 95% confidence intervals of the mean over
15 folds. Layers ordered by the size of the drop.

## What explains the difference between layers

Leakage does not track feature count: the widest layer (Gut gene families,
3,959 features) shows one of the smallest drops.

A candidate explanation is how *person-specific* each measurement is. If a layer
carries a stable individual signature, a model can identify the person rather
than the disease. Intraclass correlation across repeat samples measures this
directly — the share of variance lying between participants rather than within
them.

| Layer | Person-specificity (median ICC) | Leakage drop |
|---|---|---|
| Immune cells | 0.778 | 0.222 |
| Clinical labs | 0.469 | 0.083 |
| Gut gene families | 0.566 | 0.080 |
| Gut species | 0.540 | 0.076 |
| Plasma metabolome | 0.410 | 0.057 |

Spearman rank correlation between person-specificity and leakage drop:
**rho = 0.700, p = 0.188** (n = 5 layers).

## Secondary finding: test-set scaling

`DNN.py`'s `predict()` standardises the test fold using the test fold's own mean
and standard deviation, rather than the training scaler. This cannot be
reproduced on a single new patient, since one sample has no spread to divide by,
and it makes each prediction depend on the other samples scored alongside it.

Measured effect on AUC, paired within fold across all 150 folds:
**+0.0060, p = 0.0905** — no detectable effect. The network's first layer is
`BatchNormalization`, which appears to absorb the difference. This is a code
correctness problem, not a source of inflated results.

## Third finding: the held-out validation splits the same way

`heldout_10_fold.py` draws its held-out set with `random.sample` over sample IDs,
so the held-out set shares participants with training. Simulating the authors'
own procedure 2,000 times per layer, **69–77% of held-out samples belong to a
participant who also appears in training**.

## What this does not affect

The paper's **independent-cohort validation** (`Validation_Independent_cohorts.ipynb`)
applies pretrained models to four external cohorts — Columbia, Raijmakers and two
others — which are different people entirely. No splitting is involved, so
participant overlap cannot affect those results. That evidence stands.

## Scope and limitations

- 3 resamples per layer, not the authors' 100. Confidence intervals reflect this.
- Run on TensorFlow 2.22 / Keras 3. Two patches were needed: the authors'
  `optimizers.legacy.Adam` no longer exists, and their un-adapted `Normalization`
  layer raises under Keras 3 (it is adapted here on training data only). Neither
  touches the split logic.
- SHAP biomarker rankings were not re-derived under corrected splits. If immune
  features were selected partly for identifying individuals, those rankings may
  shift.
- The person-specificity analysis is post-hoc and correlational across five layers.

## Reproducing

```bash
pip install tensorflow scikit-learn pandas scipy matplotlib
python biomapai_split_test.py --layer immune     # and quest, specie, metabolome, kegg
python analyse_results.py
```
