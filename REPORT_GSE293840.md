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

Replicating the design with 13 model families across 100 splits, under two
feature-selection methods: a Welch t-test on log-CPM, and the negative-binomial
Wald test (PyDESeq2) that the paper's "base mean" language implies.

| | DESeq2 (as the paper used) | t-test proxy |
|---|---|---|
| Fits | 1,300 | 1,274 |
| Mean test AUC | **0.594** | 0.578 |
| Median | 0.594 | 0.580 |
| **Maximum** | **0.774** | 0.810 |
| Fits reaching >= 0.81 | **0 of 1,300** | 1 of 1,274 |
| Fits reaching >= 0.78 | 0 | — |
| Fits reaching >= 0.75 | 11 | 6 |
| Mean training AUC | 0.922 | 0.839 |

**The authoritative row is the DESeq2 one.** Over 1,300 fits with the selection
method the paper actually used, nothing reaches 0.81 and the maximum is 0.774.
The 0.810 obtained under the t-test proxy came from smaller, noisier gene panels
(median 138 genes against 224), which widen the tail.

So selection over a large search explains most of the gap but not all of it. A
search at the paper's scale moves the expected result from about 0.59 to about
0.77; the remaining ~0.04 to 0.81 is unexplained by this replication.

Three candidate explanations for the residual, none tested here: the paper
grid-searched hyperparameters within each family, where this replication used
fixed settings, which would widen its effective search; it used 15 families
against 13 here; and its p-value threshold may be adjusted rather than raw,
which would select smaller panels.

Training behaviour supports the last of these. The paper reports a training AUC
of 0.86. This replication gives 0.922 under DESeq2 and 0.839 under the t-test
proxy — so neither pipeline matches the original's degree of overfitting, and
the one that selects fewer genes is the closer match.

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

*Both replications of the paper's design. Left: 1,274 t-test-selected and 1,300
DESeq2-selected fits, against the site-only baseline and the reported 0.81.
Right: each family's mean and best split in the DESeq2 run.*

---

## Caveats on this reanalysis

- This reanalysis does **not** reproduce the reported 0.81. Its best claim is
  that the design's expected output is near 0.59 and its maximum over ~1,300
  fits is 0.774.
- 13 families against the paper's 15, and fixed hyperparameters where the paper
  grid-searched each one. This search was therefore **less** extensive than the
  original, which is part of why its maximum is lower.
- Neither selection method reproduces the paper's training AUC of 0.86 (0.922
  under DESeq2, 0.839 under the t-test), so some element of the original
  pipeline is still unmatched.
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
