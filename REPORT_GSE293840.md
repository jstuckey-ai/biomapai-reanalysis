# Plasma cell-free RNA in ME/CFS: what a reported AUC of 0.81 rests on

**Source study.** Gardella AE, Eweis-LaBolle D, Loy CJ, Belcher ED, Lenz JS,
Franconi CJ, Scofield SY, Grimson A, Hanson MR, De Vlaminck I. *Circulating
cell-free RNA signatures for the characterization and diagnosis of myalgic
encephalomyelitis/chronic fatigue syndrome.* PNAS 2025;122(33):e2507345122.
doi:[10.1073/pnas.2507345122](https://doi.org/10.1073/pnas.2507345122).
Data: [GSE293840](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293840).

**Reported result.** "A generalized linear model with least absolute shrinkage
selector operator regression trained on condition-specific signatures achieved
a test-set AUC of 0.81 and an accuracy of 77%."

---

## What this reanalysis does not claim

This study's fold hygiene is correct, and the leakage problem documented
elsewhere in this repository does not apply to it:

- Feature selection was performed **inside each training set**, not on the full
  dataset. There is no selection leakage.
- Splits were balanced on phenotype, sex **and test site**.
- A label-permutation control was run, and performance dropped as it should.
- One sample per participant, so participant-level splitting is automatic.

That is more careful than most of this literature. Two separate issues remain.

---

## 1. Phenotype is confounded with collection site

| Site | Cases | Controls | % case |
|---|---|---|---|
| Ithaca, NY | 51 | 57 | 47.2 |
| New York City, NY | 19 | 13 | 59.4 |
| Los Angeles, CA | 23 | 5 | 82.1 |

chi-square p = 0.0036. Batch is clean (p = 0.52); sex is not significant
(p = 0.18). Site and batch are partly entangled — the third batch is
Ithaca-only.

**Predicting phenotype from collection site alone gives AUC 0.620
[0.548, 0.694].** That is the floor any model has to beat before it can be said
to detect disease rather than geography.

The paper balances site within every split, which controls the confound for
in-sample estimates. It also means no split ever tests transfer to an unseen
site.

## 2. Generic models, and what happens across sites

Generic classifiers on 14,780 expressed genes, participant-level 5-fold CV,
three seeds:

| Scope | logreg (L2) | Random forest | HistGB |
|---|---|---|---|
| Pooled, 168 participants | 0.604 | 0.579 | 0.570 |
| Ithaca only, 108 participants | 0.658 | 0.661 | **0.712** |

Every pooled model sits **below** the 0.620 site-only floor. Dropping to a
single site improves all three.

Bootstrap CIs on Ithaca out-of-fold predictions: HistGB 0.727 [0.628, 0.821],
logreg 0.678 [0.571, 0.781]. The difference is +0.049 [-0.025, +0.127] — the
models are not distinguishable. Refitting the gene filter inside each fold
gives 0.709 against 0.712, so the filter carries nothing.

**Leave-one-site-out:**

| Test site | n | case/ctrl | logreg | RF | HistGB |
|---|---|---|---|---|---|
| Ithaca, NY | 108 | 51/57 | 0.580 | 0.447 | 0.400 |
| New York City | 32 | 19/13 | 0.579 | 0.460 | 0.498 |
| Los Angeles | 28 | 23/5 | 0.478 | 0.478 | 0.383 |
| **mean** | | | **0.546** | **0.462** | **0.427** |

Nothing transfers. The best within-site model falls below chance on held-out
sites. Each row is individually weak — Los Angeles has 5 controls, and the
Ithaca row trains on only 60 samples — but three sites and three models give a
consistent picture.

## 3. The reported 0.81 is the maximum of a search

The paper states: *"We highlight one particularly promising model identified
based on the highest test AUC-ROC."* The figure is therefore the best of 15
model families across 100 Monte Carlo splits — roughly 1,500 fits — reported
with a 95% CI that takes no account of having been selected that way.

Replicating the design with 13 model families across 100 splits (1,274
successful fits):

| | |
|---|---|
| Mean test AUC | **0.578** |
| Median | 0.580 |
| **Maximum** | **0.810** |
| Fits reaching >= 0.81 | **1 of 1,274 (0.1%)** |
| Fits reaching >= 0.75 | 6 |

A search at the same scale produces a maximum of 0.810 — the reported value —
from a distribution centred at 0.578.

A separate LASSO-only run over the same 100 splits (98 with enough selected
genes) gives mean **training** AUC 0.839 against the paper's 0.86, with mean
test AUC 0.577 and a maximum of 0.724. Training performance replicates; test
performance does not. Training AUC was not recorded for the 13-family search
above.

Per family:

| Family | Mean | Best split |
|---|---|---|
| pam (nearest shrunken centroids) | 0.621 | 0.708 |
| naive bayes | 0.611 | 0.727 |
| c5 tree | 0.596 | 0.777 |
| extratrees | 0.594 | 0.731 |
| random forest | 0.590 | 0.732 |
| svm rbf | 0.587 | 0.757 |
| glmnet lasso | 0.580 | 0.719 |
| glmnet ridge | 0.578 | 0.716 |
| knn | 0.577 | 0.759 |
| **nnet** | **0.565** | **0.810** |
| rpart | 0.546 | 0.703 |
| lda | 0.542 | 0.718 |
| svm linear | 0.519 | 0.718 |

The family that produced the maximum is **below average by mean**
(fourth-lowest of thirteen, 0.565) and **among the highest in variance**
(third-highest, sd 0.081), while the two best families by mean — nearest
shrunken centroids and naive Bayes — peak at 0.708 and 0.727. Selecting on the
maximum does not find the best model; it favours a noisier one. The paper's winner was GLMNET Lasso and
this replication's was a neural net — which family wins is close to a coin toss.

![AUC distribution against the reported value](selection_bias_gse293840.png)

*1,274 fits replicating the paper's design. Left: the distribution of test AUCs,
with the mean, the site-only baseline, and the reported 0.81 at the extreme.
Right: each family's mean against its single best split.*

---

## Caveats on this reanalysis

- The paper's feature selection uses DESeq2 ("base mean"). This replication uses
  a median-of-ratios base mean with a Welch t-test on log-CPM as a proxy.
  Training AUC replicates closely (0.839 vs 0.86), which suggests the proxy is
  reasonable, but it is not the same test.
- 13 families against the paper's 15, and mostly fixed hyperparameters where the
  paper grid-searched each one. This search was therefore **less** extensive than
  the original and still reached 0.810.
- Leave-one-site-out rows have small test sets and, for the Ithaca row, a small
  training set. They are suggestive together, not individually conclusive.
- SHAP or coefficient-level biomarker claims from the original have not been
  re-examined here.

## What would settle it

An external cohort. Every estimate in the paper and in this reanalysis comes
from the same 168 participants. A second, independently collected cell-free RNA
cohort would separate a real signal from a site-specific one, and would make the
selection question moot.

## Reproducing

```bash
python gse293840_cfrna_benchmark.py
```

Downloads the count matrix on first run; `gse293840_meta.csv` ships with the
repository. Expect about four minutes.
