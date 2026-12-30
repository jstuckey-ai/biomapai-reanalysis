# ME/CFS machine learning: three validation failures across three labs

Three related pieces of work:

1. **A reproduction of [BioMapAI](https://github.com/ohlab/BioMapAI)** (Xiong et al.,
   *Nature Medicine* 2025) showing that its cross-validation splits folds over
   samples rather than participants, which inflates reported performance.
2. **An open cross-cohort benchmark** pooling every public ME/CFS gut metagenome
   cohort, plus a blood metabolome benchmark, with participant-level and
   leave-one-cohort-out validation throughout.
3. **A reanalysis of GSE293840** (Gardella et al., *PNAS* 2025), whose reported
   diagnostic AUC of 0.81 sits far above what its own design yields: mean 0.594
   over 1,300 fits, maximum 0.774, with no transfer to a held-out collection
   site — see [REPORT_GSE293840.md](reports/REPORT_GSE293840.md).

Everything here downloads its own data from public sources and runs end to end.
No data is redistributed.

---

## 1. The cross-validation issue

`Cross_validation.py` in the BioMapAI repository splits folds with
`StratifiedKFold` over **samples**. The cohort contributes repeat samples per
participant across timepoints, so one participant's samples can land on both
sides of a split — the model can be tested on a person it was trained on.

Re-running the authors' own network on their own published inputs, changing only
the split to `StratifiedGroupKFold(groups=participant)`:

| Omics layer | Features | Sample-level AUC | Participant-level AUC | Drop |
|---|---|---|---|---|
| Immune cells | 311 | 0.777 [0.736, 0.817] | 0.554 [0.499, 0.609] | **0.222** |
| Gut gene families | 3,959 | 0.734 | 0.654 | 0.080 |
| Gut species | 118 | 0.705 | 0.629 | 0.076 |
| Plasma metabolome | 730 | 0.701 | 0.644 | 0.057 |
| Clinical labs | 48 | 0.654 | 0.571 | 0.083 |

Three balanced resamples × 5 folds per layer, the authors' hyperparameters
throughout (500 epochs, batch 64, Adam 5e-4, L2 8e-3).

Under participant-level splitting the immune layer is no longer distinguishable
from chance (p = 0.053).

**The held-out validation splits the same way.** `heldout_10_fold.py` draws its
held-out set with `random.sample` over sample IDs. Simulating that procedure
2,000 times per layer, **69–77% of held-out samples share a participant with
training**.

### What this does not affect

The paper's **independent-cohort validation** applies pretrained models to four
external cohorts of different people. No splitting is involved, so participant
overlap cannot apply. That evidence stands.

Four of five layers retain a clear signal under participant-level splitting.

### A third observation, with no effect

`DNN.py`'s `predict()` standardises the test fold using the test fold's own mean
and standard deviation rather than the training scaler. This cannot be reproduced
on a single new patient, and makes each prediction depend on the other samples
scored alongside it. Measured effect on AUC, paired within fold across 150 folds:
**+0.006, p = 0.09** — no detectable impact. A code-correctness point, not a
source of inflation. Reported here so the record is complete.

### Why this matters beyond one paper

The same pattern appears in an unrelated group's data. In the Germain *et al.*
(*JCI Insight* 2022) blood metabolome cohort — 404 samples from 105 participants —
sample-level splitting gives **AUC 0.992–0.997**, and participant-level splitting
gives **0.760–0.821**. A near-perfect classifier that is largely memorisation.

---

## 2. The benchmark

### Gut metagenome — four cohorts, 622 participants

| Cohort | Samples | Participants | Case / Control | Source |
|---|---|---|---|---|
| Jackson | 479 | 239 | 319 / 160 | BioMapAI repo (MetaPhlAn4) |
| Columbia | 190 | 190 | 99 / 91 | BioMapAI repo (MetaPhlAn4) |
| Raijmakers | 93 | 93 | 49 / 44 | BioMapAI repo (MetaPhlAn4) |
| Nagy-Szakal 2017 | 100 | 100 | 50 / 50 | curatedMetagenomicData (MetaPhlAn3) |

A systematic ENA search found **no fifth public cohort**: of 24 ME/CFS studies,
two are shotgun gut metagenomes (both already here), three are 16S or 18S
amplicon, one is saliva, and the rest are host genomics.

**Leave-one-cohort-out** — train on three cohorts, test entirely on the fourth.
Different people, sites and sequencing runs, so participant leakage is
structurally impossible.

| Model | Columbia | Jackson | Nagy-Szakal | Raijmakers | Mean | Worst |
|---|---|---|---|---|---|---|
| CatBoost | 0.774 | 0.687 | 0.726 | 0.796 | **0.746** | **0.687** |
| LightGBM | 0.774 | 0.686 | 0.729 | 0.742 | 0.733 | 0.686 |
| XGBoost | 0.777 | 0.680 | 0.736 | 0.737 | 0.732 | 0.680 |
| Random forest | 0.728 | 0.667 | 0.656 | 0.864 | 0.729 | 0.656 |
| Logistic regression | 0.662 | 0.676 | 0.758 | 0.473 | 0.642 | 0.473 |

The worst-case column matters more than the mean: random forest's high average
hides a weak cohort, while the boosters are consistent everywhere.

Only the Jackson cohort has repeat samples per participant. The other three are
one sample per person, so the splitting issue cannot arise in them.

### Blood metabolome — two cohorts

Jackson (414 samples, 236 participants) and Germain 2022 (404 samples,
105 participants), sharing 553 metabolites. Both used the Metabolon platform; a
third cohort on a different platform shared only 33 metabolites with Jackson and
was excluded. Metabolomics has no equivalent of a fixed taxonomy, so
cross-platform pooling is generally not possible.

| | AUC |
|---|---|
| Within-cohort, participant-level (CatBoost) | **0.807** |
| Cross-cohort, Jackson → Germain (MLP) | 0.715 |
| Cross-cohort, Jackson → Germain (logistic regression) | 0.707 |

Blood outperforms gut and is more practical to sample.

### Sampling after exertion improves classification

The Germain cohort drew blood before and after a two-day exercise challenge.
Using participant-level predictions:

| Timepoint | AUC |
|---|---|
| Day 1, pre-exercise | 0.731 |
| Day 1, post-exercise | 0.770 |
| Day 2, pre-exercise | 0.757 |
| Day 2, post-exercise | **0.820** |
| Pooled pre | 0.744 |
| Pooled post | 0.794 |

Post-exertional malaise is the cardinal ME/CFS symptom and the two-day exercise
test is the standard way to provoke it. The molecular signal tracks it.

Caveat: pre and post predictions come from the same cross-validation over the
same participants, so these are not independent comparisons. Suggestive, not
established.

### Deep learning does not help

| Model | Within-cohort | Cross-cohort |
|---|---|---|
| CatBoost | **0.801** | 0.652 |
| MLP | 0.710 | **0.715** |
| 1D CNN (pathway-ordered) | 0.576 | 0.631 |

The CNN orders metabolites by biochemical super-pathway so that neighbouring
features are genuinely related — a convolution over arbitrarily ordered columns
would be meaningless. It still performs worst.

Boosting fits a cohort tightly; simpler, heavily regularised models transfer
between cohorts better.

---

## 3. What remains unresolved

**Is the signal specific to ME/CFS, or does it mark post-infectious illness
generally?**

Against unrelated chronic disease, there is evidence of specificity. Scoring each
disease against that study's own healthy controls:

| Condition | AUC (logreg / RF) |
|---|---|
| ME/CFS (independent cohort) | 0.758 / 0.670 |
| Crohn's disease | 0.602 / 0.652 |
| Parkinson's disease | 0.529 / 0.554 |
| Ulcerative colitis | 0.449 / 0.481 |

Against *post-infectious fatigue*, it is unresolved. The only public comparator
is 31 Q-fever fatigue samples. With the whole Raijmakers cohort held out of
training, random forest separates ME/CFS from Q-fever fatigue at
**AUC 0.622, 95% CI [0.497, 0.743]** — underpowered, and consistent with anything
from no separation to moderate.

Settling it needs a few hundred non-ME/CFS post-infectious fatigue samples. None
exist in usable public form.

---

## 3. Cell-free RNA: a reported 0.81 that is a search maximum

[Gardella et al., *PNAS* 2025](https://doi.org/10.1073/pnas.2507345122) report a
test-set AUC of 0.81 for diagnosing ME/CFS from plasma cell-free RNA in 93 cases
and 75 controls (GSE293840).

Their fold hygiene is correct — feature selection inside each training set,
splits balanced on phenotype, sex and site, a label-permutation control — so the
leakage issue above does not apply. Two other things do.

**Phenotype is confounded with collection site** (chi-square p = 0.0036; Los
Angeles is 82% cases against Ithaca's 47%). Site alone predicts phenotype at
**AUC 0.620**. Because every split is site-balanced, no split tests transfer to
an unseen site — and leave-one-site-out gives 0.427 to 0.546, at or below chance.

**The 0.81 is the best of 15 model families across 100 splits.** Replicating the
design with 13 families across 100 splits (1,274 fits):

| | DESeq2 | t-test proxy |
|---|---|---|
| Fits | 1,300 | 1,274 |
| Mean test AUC | **0.594** | 0.578 |
| Maximum | **0.774** | 0.810 |
| Fits reaching >= 0.81 | **0 of 1,300** | 1 of 1,274 |

Under the selection method the paper actually used, nothing in 1,300 fits
reaches 0.81. So selection over a large search explains most of the gap — it
moves the expected result from ~0.59 to ~0.77 — but not all of it. This
reanalysis does not reproduce 0.81, and says so.

Training AUC does replicate: 0.843 against the paper's 0.86, compared
like-for-like on LASSO. The gap is in test performance alone.

![AUC distribution](figures/selection_bias_gse293840.png)

Full write-up: [REPORT_GSE293840.md](reports/REPORT_GSE293840.md).

---

## Running it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python biomapai_split_test.py --layer immune    # also quest, specie, metabolome, kegg
python analyse_results.py                       # figure + report
python cross_cohort_benchmark.py                # leave-one-cohort-out, 3 cohorts
python benchmark_v2_four_cohorts.py             # 4 cohorts, feature-space check
python gbm_comparison.py                        # RF vs LightGBM / XGBoost / CatBoost
python metabolome_benchmark.py                  # blood benchmark + exercise effect
python specificity_test.py                      # ME/CFS vs Q-fever fatigue
python chronic_illness_test.py                  # vs MS, Parkinson's, IBD, RA
python deep_learning_test.py                    # MLP, pathway-ordered CNN
python gse293840_cfrna_benchmark.py              # cell-free RNA: confounds + search distribution
```

Each script downloads what it needs on first run.

## Reproducibility notes

- Run on TensorFlow 2.22 / Keras 3. Two patches were needed to run the authors'
  code: `optimizers.legacy.Adam` no longer exists, and their un-adapted
  `Normalization` layer raises under Keras 3 (it is adapted here on training data
  only). Neither touches the split logic. `biomapai_split_test.py` documents how
  to run their code unmodified under TensorFlow 2.15.
- Three resamples per layer, not the authors' 100. Confidence intervals reflect this.
- The MetaPhlAn3 cohort is bridged by restricting to the 520 species without an
  SGB identifier, which carry ~92% of total abundance. Results on 520 vs 904
  species differ by under 0.02 AUC.
- SHAP biomarker rankings have not been re-derived under corrected splits.

## Data sources

- BioMapAI: https://github.com/ohlab/BioMapAI
- curatedMetagenomicData: https://bioconductor.org/packages/curatedMetagenomicData
- ENA / SRA: https://www.ebi.ac.uk/ena

## Licence

MIT. See `LICENSE`.
