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

## Sequencing depth alone

Within Ithaca, cases were sequenced less deeply than controls, and total depth
alone separates them at **AUC 0.676** (two-sided p = 0.0017). Over all 168
participants the figure is 0.574 (p = 0.10). The generic models reach 0.658 to
0.712 within Ithaca, so those results cannot be told apart from a difference in
depth. Values for each site are in `results/gse293840_depth_baseline.csv`.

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
| Mean training AUC, LASSO only | 0.843 | 0.839 |

(The 13-family mean training AUC is 0.922, but that averages families such as
random forest that reach 1.0 on training data, so it is not comparable with the
paper's single-model figure. The LASSO-only row is the like-for-like one. The
1,274-fit t-test search did not record training AUC; its 0.839 comes from a
LASSO-only run over the same 100 splits.)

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

Training behaviour does **not** discriminate between them. Compared
like-for-like on LASSO alone, this replication gives a mean training AUC of
0.843 under DESeq2 and 0.839 under the t-test, against the paper's 0.86. Both
reproduce the original's degree of overfitting closely, so the training numbers
offer no evidence about which selection rule the paper used.

Per family, DESeq2 run:

| Family | Mean | SD | Best split |
|---|---|---|---|
| glmnet ridge | 0.632 | 0.059 | 0.763 |
| pam (nearest shrunken centroids) | 0.626 | 0.064 | 0.768 |
| naive bayes | 0.613 | 0.075 | 0.768 |
| **svm linear** | 0.607 | 0.071 | **0.774** |
| lda | 0.606 | 0.065 | 0.757 |
| nnet | 0.603 | 0.065 | 0.749 |
| extratrees | 0.599 | 0.064 | 0.744 |
| svm rbf | 0.598 | 0.060 | 0.732 |
| random forest | 0.587 | 0.059 | 0.735 |
| glmnet lasso | 0.586 | 0.060 | 0.705 |
| knn | 0.575 | 0.067 | 0.753 |
| c5 tree | 0.565 | 0.061 | 0.727 |
| rpart | 0.523 | 0.075 | 0.743 |

**The winning family is not the best family.** In the DESeq2 run the maximum
came from linear SVM, which ranks fourth of thirteen by mean; the best family by mean, ridge regression, peaks lower at
0.763. In the t-test run the maximum came from a neural net instead. Which
family tops a search of this size is unstable between runs, and in neither case
is it the family that performs best on average — which is what makes a reported
maximum a poor estimate of what the method does. The paper's winner was GLMNET Lasso and
this replication's was a neural net — which family wins is close to a coin toss.

![AUC distribution against the reported value](../figures/selection_bias_gse293840.png)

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
- Training AUC does replicate (0.843 under DESeq2, 0.839 under the t-test,
  against the paper's 0.86, compared like-for-like on LASSO), so the gap is in
  test performance alone.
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
