# Long COVID blood datasets: first pass

**Status: exploratory, 1 January 2027.** Most of this tests public datasets. Two published
classifiers were also rebuilt from their papers' methods and data, not from the authors' code.
None of it has been checked with the authors.

## Summary

1. Within a single dataset, blood RNA separates long COVID from comparison groups at AUC 0.57 to 1.00.
2. Most of that does not carry over. Trained on one dataset and tested on another, the average AUC
   is 0.46, where 0.5 is chance.
3. In the largest dataset the same method separates two groups who **both** have long COVID at 0.99,
   so its near-perfect scores cannot be read as detection of illness.
4. In the one dataset holding ME/CFS, long COVID and healthy people together, each illness differs
   from healthy people, and the two do not clearly differ from each other. It has 47 people.
5. Models trained on long COVID blood RNA do not recognise ME/CFS in three separate datasets
   (AUC 0.44 to 0.54). Those datasets barely separate ME/CFS from controls even when a model is
   trained on them directly, so this does not show that the illnesses differ.
6. Klein et al. (*Nature*, 2023) holds up within its own data. Cortisol alone scores 0.97, and the
   other hormones and cytokines reach 0.90 without it. Later studies have not confirmed the
   cortisol finding.
7. In Dunstan et al. (*EBioMedicine*, 2026), the small panel's headline AUC depends on choosing
   metabolites from everyone, including the people it is then tested on.

## Within each dataset

Logistic regression on expressed genes, five folds, three seeds. Intervals resample whole people.
p-values shuffle labels between people 500 times.

| Dataset | People (cases / others) | Split by sample | Split by person | p |
|---|---|---|---|---|
| GSE226260 cohort 1, long COVID vs recovered | 28 / 8 | 0.975 | 0.932 (0.872 to 0.977) | 0.002 |
| GSE226260 cohort 2, long COVID vs recovered | 18 / 20 | 0.955 | 0.797 (0.686 to 0.896) | 0.002 |
| GSE295721, vs healthy and recovered, all visits | 204 / 45 | 0.975 | 0.975 (0.958 to 0.989) | 0.002 |
| GSE270045, long COVID with fatigue vs healthy | 19 / 17 | one sample each | 1.000 | 0.002 |
| GSE251849, vs healthy and recovered | 11 / 12 | one sample each | 0.568 (0.336 to 0.786) | 0.28 |
| GSE275334 gene panel, long COVID vs healthy | 15 / 18 | one sample each | 0.810 (0.642 to 0.944) | 0.004 |
| GSE275334 gene panel, ME/CFS vs healthy | 14 / 18 | one sample each | 0.845 (0.692 to 0.962) | 0.002 |
| GSE275334 gene panel, ME/CFS vs long COVID | 14 / 15 | one sample each | 0.587 (0.385 to 0.786) | 0.29 |

Repeat samples inflate the score clearly in GSE226260 cohort 2. In GSE295721 only people with long
COVID were sampled more than once, and the split makes no difference.

## Should the high scores be believed?

| Comparison | AUC | AUC from 50 random genes |
|---|---|---|
| GSE295721: long COVID vs healthy | 0.992 | 0.87 |
| GSE295721: long COVID vs recovered | 0.999 | 0.88 |
| GSE295721: long COVID main group vs long COVID trajectory group | **0.989** | 0.92 |
| GSE295721: long COVID first visit vs follow-up | **0.926** | 0.84 |
| GSE295721: healthy vs recovered, no long COVID in either | **0.864** | 0.78 |
| GSE270045: long COVID with fatigue vs healthy | 1.000 | 0.99 |
| GSE226260 cohort 1: long COVID vs recovered | 0.932 | 0.76 |
| GSE226260 cohort 2: long COVID vs recovered | 0.797 | 0.58 |
| GSE226260 cohort 2: 3 to 6 months vs over 12 months | **0.575** | 0.57 |

Bold rows are controls that should score low if the model reads long COVID. When almost any 50 genes
separate two groups, the whole sample has shifted. Differences in how groups were collected or
processed would do that. So could a large real change in blood cell mix, and the GEO records do not
list processing batches, so this cannot be settled here. GSE226260 cohort 2 is the most credible of
the RNA datasets: its control scores low and random genes do little.

## Does a signal carry over?

Rows are the training dataset, columns the test dataset. 10,912 genes shared by all five.

| Trained on | 226260 c1 | 226260 c2 | 251849 | 270045 | 295721 |
|---|---|---|---|---|---|
| GSE226260 cohort 1 (PBMC) | – | 0.41 | 0.48 | 0.20 | 0.50 |
| GSE226260 cohort 2 (blood) | 0.48 | – | 0.60 | 0.37 | **0.66** |
| GSE251849 (PBMC) | 0.44 | 0.55 | – | 0.00 | 0.40 |
| GSE270045 (blood) | 0.32 | 0.54 | 0.35 | – | **0.63** |
| GSE295721 (blood) | 0.46 | 0.60 | 0.50 | **0.69** | – |
| The other four pooled | 0.36 | 0.58 | 0.58 | 0.47 | 0.61 |

Bold marks single-dataset transfers whose 95% interval lies above 0.5. All three are between
whole-blood datasets, so a weak shared signal there is possible. Values far below 0.5 mean the two
datasets differ in opposite directions, which also points to dataset-specific effects.

## ME/CFS and long COVID side by side (GSE275334)

| Test | AUC (95% interval) |
|---|---|
| Trained on ME/CFS vs healthy, tested on long COVID vs unseen healthy | 0.753 (0.591 to 0.915) |
| Trained on long COVID vs healthy, tested on ME/CFS vs unseen healthy | 0.845 (0.671 to 0.974) |

The three groups were spread over all six assay cartridges, and age and sex alone give 0.51 to 0.62.
One caution: the housekeeping-gene scaling factor, which reflects the amount and quality of RNA,
separates ME/CFS from healthy people at 0.754 by itself. Both tests also share one healthy group, so
anything unusual about that group would make both illnesses look alike.

## Long COVID models pointed at separate ME/CFS datasets

`long_covid_to_mecfs.py`. Each dataset is standardised gene by gene without using labels. Intervals
resample people, or twin pairs.

| Tested on | People | Trained on five long COVID datasets, pooled | Trained on itself, cross-validated |
|---|---|---|---|
| GSE128078 ME/CFS, whole blood | 25 | 0.54 (0.41 to 0.67) | 0.44 |
| – samples taken before exercise only | 25 | 0.60 (0.36 to 0.82) | 0.37 |
| GSE293840 ME/CFS, plasma cell-free RNA | 168 | 0.44 (0.34 to 0.53) | 0.61 |
| GSE16059 ME/CFS, twins | 32 pairs | 0.49 (0.40 to 0.57) | 0.44 |
| GSE67311 fibromyalgia, whole blood | 129 | 0.56 (0.47 to 0.66) | 0.59 |

The reverse direction (0.47 to 0.64 with ME/CFS datasets pooled), and training on one ME/CFS dataset
to test on another (0.38 to 0.62), show no reliable transfer either. The last column limits what this can show: a dataset with little signal of its own cannot
reveal a shared one. A fair test needs both illnesses measured together in one laboratory, as in
GSE275334, with many more people.

## Two published classifiers rebuilt

`long_covid_published.py`. Repeated cross-validation by person.

**Klein et al. 2023** ([paper](https://doi.org/10.1038/s41586-023-06651-y); published AUC 0.94 for
the full model and 0.96 for cortisol). Long COVID against healthy and recovered people combined.

| Test | AUC (95% interval) |
|---|---|
| All features, people with under 5% missing values, logistic regression | 0.926 (0.870 to 0.971) |
| Cortisol alone | 0.966 (0.935 to 0.987) |
| Cortisol alone, after removing its trend with time of day | 0.960 (0.925 to 0.986) |
| Cytokines and hormones without cortisol | 0.904 (0.851 to 0.947) |
| Flow cytometry | 0.907 (0.863 to 0.946) |
| Control: recovered vs healthy, cytokines and hormones | 0.499 (0.378 to 0.620) |
| Number of missing values alone, everyone included | 0.807 (0.744 to 0.865) |

Values were missing far more often for comparison groups than for long COVID, so how they are filled
in matters. Among fully measured people the result stands without that help. The public file for the
study's outside cohort holds only long COVID patients, so its external test cannot be repeated.

Cortisol has not been confirmed elsewhere: studies in a
[2024 preprint](https://doi.org/10.1101/2024.11.07.24316777), a
[Stanford cohort](https://pmc.ncbi.nlm.nih.gov/articles/PMC12650455/) and a
[Rome cohort](https://pmc.ncbi.nlm.nih.gov/articles/PMC12816214/) did not find the same low values.

**Dunstan et al. 2026** ([paper](https://doi.org/10.1016/j.ebiom.2026.106591); 65 long COVID, 64
others). The random forests reproduce the paper closely.

| Model | Published | Rebuilt |
|---|---|---|
| Serum | 0.654 | 0.644 (0.557 to 0.738) |
| Urine | 0.673 | 0.672 (0.581 to 0.760) |
| Serum and urine | 0.702 | 0.691 (0.598 to 0.775) |
| Panel of 28, metabolites ranked on everyone | 0.808 | 0.792 (0.705 to 0.865) |
| Panel of 28, metabolites ranked inside each training fold | not reported | **0.684 (0.591 to 0.764)** |

With labels shuffled, so that nothing real can be found, the same panel procedure averages 0.639
when metabolites are ranked on everyone and 0.491 when they are ranked inside each fold. The fair
score of 0.684 is still above 97.5% of shuffled results (0.637), so a modest signal remains. The
authors state that the panel needs outside validation.

## Limits

- Comparison groups differ between datasets (healthy, recovered, or both), as do cell type, kit and
  time since infection. Poor transfer does not prove that no common signal exists.
- Four GSE295721 samples are left out because their names differ between GEO and the count file.
- The gene panel study chose its genes for immune exhaustion. Only 47 people were tested.
- The two published classifiers were rebuilt from the papers' descriptions. Small differences from
  the authors' own code are likely.

## Reproducing

```bash
python long_covid_tests.py      # about 7 min with 4 processes
python long_covid_checks.py     # about 2 min
python long_covid_to_mecfs.py   # about 3 min
python long_covid_published.py  # about 30 min with 4 processes
```
