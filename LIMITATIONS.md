# Limitations

This repository criticises the validation practices of published work. It would
be inconsistent not to state its own limits first. Read this before citing
anything here.

## What this work does not claim

**It does not claim any of the studies examined are wrong about ME/CFS
biology.** Every finding here concerns how performance was estimated, not
whether a biological signal exists. A classifier can be badly validated and the
underlying biology still be real.

**It does not claim misconduct.** Every issue documented here is an ordinary
methodological error of a kind that appears throughout the biomarker
literature. In one case (Gardella et al.) the fold hygiene is actively better
than most published work.

**It does not produce a usable diagnostic.** Nothing here should be read as
progress toward a clinical test. The best honest cross-cohort figure in this
repository is an AUC in the low 0.70s, which is not diagnostically useful.

**It does not establish mechanism, and therefore says nothing about
treatment.** Classification requires only correlation. Treatment requires
causation, and discriminative models are biased *against* finding causal
features: they select whatever separates groups most cleanly, which is often
the most downstream consequence of illness (reduced activity, altered sleep,
medication) rather than its cause.

## Limits that apply to everything here

**No external validation exists anywhere in this work.** Every estimate comes
from reanalysis of public data. There is no held-out cohort collected
independently of the ones analysed.

**No primary data was collected**, and no clinical expertise was involved in
defining cases, interpreting biology, or judging whether a signal is
physiologically plausible.

**This has not been peer reviewed**, and the author is not affiliated with a
research institution.

**All cohorts are small by machine-learning standards.** The largest single
cohort used is 239 participants; the largest pooled set is 622. Confidence
intervals on AUC at these sizes are roughly +/- 0.10, which is wide enough that
many of the differences discussed here are not individually significant.

**Public ME/CFS data is a biased sample.** Cohorts skew toward patients well
enough to attend a clinic and give blood. The most severely affected — who are
housebound or bedbound — are largely absent from every dataset used here.

## Per-study limits

### BioMapAI (Xiong et al., *Nature Medicine* 2025)

- **Their independent-cohort validation is unaffected by this critique** and
  remains the stronger part of the paper. The leakage issue concerns
  cross-validation and held-out splitting only.
- All five omics layers retain some signal under participant-level splitting. It is
  modest: 0.57 to 0.65 with their network, 0.57 to 0.71 with logistic regression,
  against 0.565 for age and sex alone.
- These reruns score below the published figures even under the published split (immune
  0.766 against 0.818, combined 0.866 against 0.915). Repeating their exact ten-fold design ten
  times gave 0.733 and 0.829. The cause is unknown. Their held-out results are reproduced.
  Comparisons here are between arms of the same rerun, never between a rerun and the paper.
- The feature-selection result uses expected gradients in place of KernelSHAP. It
  recovers 64 to 71 of the authors' 154 features, so it tests their recipe, not their
  exact feature list. The two methods agree closely on the immune layer, the only one
  where KernelSHAP was run. Rankings move more when the network is retrained.
- The authors may have handled either step differently for the published results. They
  were asked on 1 January 2027; any reply will be reflected here.
- Reproduced under TensorFlow 2.22 / Keras 3, which required two patches to run
  the authors' code at all: `optimizers.legacy.Adam` no longer exists, and
  their `Normalization` layer is never adapted, which raises under Keras 3.
  Neither patch touches the split logic, but the environment is not identical
  to the original.
- Three balanced resamples per layer, against the authors' 100. Intervals
  reflect that.
- The named biomarkers in the original have **not** been tested one by one under
  corrected splits. They may or may not survive.
- A third issue was investigated and found to have no effect: `DNN.py`'s
  `predict()` standardises the test fold on its own statistics. Measured impact
  +0.006, p = 0.09 across 150 folds. Reported here so the record is complete,
  not as evidence of inflation.

### Four-cohort gut benchmark

- MetaPhlAn3 and MetaPhlAn4 cohorts are bridged by restricting to the 520
  species without an SGB identifier. This discards taxa and is an approximation.
- Only the Jackson cohort contains repeat samples per participant. The
  splitting issue cannot arise in the other three.
- The chronic-illness specificity comparison scores each disease against *that
  study's own* healthy controls, not against a shared protocol. Differences
  between diseases are therefore confounded with differences between studies.
- **The central specificity question is unresolved.** Whether the signal marks
  ME/CFS specifically or post-infectious illness generally cannot be settled
  with 31 Q-fever fatigue samples: AUC 0.622, 95% CI [0.497, 0.743].

### GSE130353, exercise, twin and fibromyalgia datasets

- GSE130353 has 10 people per group. Its null result at even sequencing depth does not
  show that no difference exists, and the separation of both fatigue groups from
  non-fatigued people with Q-fever antibodies (0.933) is a lead only.
- The twin result illustrates a known effect of splitting matched pairs. It is not a new
  finding.
- Gradient boosting is off by default in `split_tests.py` because it takes hours on full
  arrays.

### Blood metabolome benchmark

- Two cohorts only, both on the Metabolon platform. A third cohort was excluded
  because only 33 metabolites matched across platforms — cross-platform pooling
  of metabolomics is generally not possible, which caps this line of work.
- The pre- versus post-exercise comparison uses predictions from the same
  cross-validation over the same participants. Those are not independent
  comparisons, and the apparent improvement after exertion is suggestive only.

### GSE293840 cell-free RNA (Gardella et al., *PNAS* 2025)

- **This reanalysis does not reproduce the reported AUC of 0.81** and does not
  claim to. Its claim is narrower: the design's expected output is near 0.59,
  and its maximum over ~1,300 fits is 0.774.
- 13 model families against the paper's 15, with fixed hyperparameters where
  the paper grid-searched each family. This search is therefore *less* extensive
  than the original, which is part of why its maximum is lower.
- Feature selection was run both ways — a Welch t-test proxy and PyDESeq2 — and
  they disagree on the maximum (0.810 vs 0.774). The DESeq2 run is treated as
  authoritative, but the disagreement is itself a limitation.
- The paper's p-value threshold may be adjusted rather than raw. This was not
  tested, and it would change the size of the selected gene panels.
- Leave-one-site-out rows are individually underpowered: Los Angeles has 5
  controls, and the Ithaca row trains on only 60 samples. The pattern across
  three sites and three models is the evidence, not any single row.
- The site confound reported here was **already controlled for** by the authors,
  who balanced every split on collection site. The criticism is that balancing
  within splits never tests transfer to an unseen site — not that they ignored it.

## Corrections made during this work

Several claims in this repository were stated, checked, and withdrawn. They are
listed because a reader should know the error rate of the process that produced
the rest.

| Claim made | Why it was withdrawn |
|---|---|
| Feature count explains the size of the leakage effect | Falsified by the KEGG layer |
| Logistic regression generalises better than the DNN | Compared on different feature spaces; like-for-like was 0.614 vs 0.629 |
| The models detect generic fatigue, not ME/CFS | Rested on an in-sample Q-fever test — the exact error being criticised |
| A search at the paper's scale reproduces 0.81 exactly | True only under the t-test proxy; DESeq2 reaches 0.774 and nothing hits 0.81 |
| Selection on the maximum finds the noisiest model | The DESeq2 winner was above average by mean; the supportable claim is only that the winner is never the best family by mean |
| Smaller gene panels match the paper's training behaviour | Compared a 13-family average against a single-model run; like-for-like, both selection methods give ~0.84 |
| The immune layer is at chance under participant-level splitting | The ten-fold interval is 0.511 to 0.628, and logistic regression gives 0.655 (p = 0.002) |
| Monocyte gene expression separates ME/CFS from healthy controls (GSE130353, AUC 0.734) | Sequencing depth alone gives 0.790; at even depth gene expression gives 0.450 (p = 0.60) |
| The UK ME/CFS Biobank is open without institutional affiliation | Their application page requires institutional support |

## What would resolve the main open questions

- **Specificity:** several hundred non-ME/CFS post-infectious fatigue samples,
  profiled on a matching platform. The UK ME/CFS Biobank (which holds multiple
  sclerosis and Long Covid arms under one protocol) is the best candidate.
- **Whether BioMapAI's published results used these exact steps:** confirmation from the
  authors.
- **The residual gap in the GSE293840 replication:** the authors' own code, or
  confirmation of their p-value threshold and hyperparameter grids.
- **Whether any of this is causal:** genetic data. DecodeME's loci are upstream
  by construction in a way that no expression signature can be.
