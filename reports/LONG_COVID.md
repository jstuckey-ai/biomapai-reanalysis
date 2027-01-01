# Long COVID blood datasets: first pass

**Status: exploratory, 1 January 2027.** These are tests of public datasets, not reruns of any
paper's published classifier. Nothing here corrects a published result.

## Summary

1. Within a single dataset, blood RNA separates long COVID from comparison groups at AUC 0.57 to 1.00.
2. Most of that does not carry over. Trained on one dataset and tested on another, the average AUC
   is 0.46, where 0.5 is chance.
3. In the largest dataset the same method separates two groups who **both** have long COVID at 0.99,
   so its near-perfect scores cannot be read as detection of illness.
4. In the one dataset holding ME/CFS, long COVID and healthy people together, each illness differs
   from healthy people, and the two do not clearly differ from each other. It has 47 people.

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

## Limits

- Comparison groups differ between datasets (healthy, recovered, or both), as do cell type, kit and
  time since infection. Poor transfer does not prove that no common signal exists.
- Four GSE295721 samples are left out because their names differ between GEO and the count file.
- The gene panel study chose its genes for immune exhaustion. Only 47 people were tested.
- No published long COVID classifier has been rerun yet.

## Reproducing

```bash
python long_covid_tests.py      # about 7 min with 4 processes
python long_covid_checks.py     # about 2 min
```
