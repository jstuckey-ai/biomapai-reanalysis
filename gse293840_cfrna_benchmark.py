"""
Plasma cell-free RNA in ME/CFS (GSE293840) — reanalysis.

Source study: Gardella et al., PNAS 2025, "Circulating cell-free RNA signatures
for the characterization and diagnosis of myalgic encephalomyelitis/chronic
fatigue syndrome." doi:10.1073/pnas.2507345122. Headline result: test-set
AUC 0.81 from a GLMNET Lasso model.

This script asks three questions of the public data.

1. Is phenotype confounded with collection site, and how much does site alone
   predict?
2. How do generic classifiers do under pooled CV, within a single site, and
   across held-out sites?
3. The paper reports the single highest test AUC across 15 model families and
   100 Monte Carlo splits. What does the full distribution of that search look
   like?

Findings (see reports/REPORT_GSE293840.md):
  - Phenotype x site is confounded (chi2 p = 0.0036); site alone gives AUC 0.620.
  - Within Ithaca alone (108 participants, 51/57): AUC 0.712 over three seeds;
    the seed-0 out-of-fold estimate is 0.727 [0.628, 0.821].
  - Within Ithaca, sequencing depth alone gives 0.676 (cases are shallower,
    p = 0.0017), so the within-site figure above may partly reflect depth.
  - Leave-one-site-out: 0.427-0.546, at or below chance.
  - Replicating the paper's design with PyDESeq2 selection (the authoritative
    run, 1,300 fits): mean AUC 0.594, max 0.774, and no fit reaching 0.81.
    NOTE: this script implements the faster Welch t-test proxy, which gives
    mean 0.578 and max 0.810 over 1,274 fits. The DESeq2 run is in
    gse293840_deseq2_search.py and is reported in reports/REPORT_GSE293840.md.

Note on fidelity: the paper's feature selection uses DESeq2 ("base mean").
This script uses a median-of-ratios base mean with a Welch t-test on log-CPM as
a proxy. In a LASSO-only run over the same splits, mean training AUC was 0.839
against the paper's 0.86, which suggests the proxy is reasonable, but it is not
identical.

Requires gse293840_meta.csv (sample metadata extracted from the GEO record),
shipped alongside this script. The count matrix is downloaded on first run.
"""

import os
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     StratifiedShuffleSplit)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

COUNTS_URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE293nnn/GSE293840/"
              "suppl/GSE293840_raw_counts_all.csv.gz")
COUNTS_FILE = "cfrna_data/GSE293840_raw_counts_all.csv.gz"
META_FILE = "inputs/gse293840_meta.csv"
SEEDS = (0, 1, 2)


# ----------------------------------------------------------------- load

def load():
    os.makedirs("cfrna_data", exist_ok=True)
    if not os.path.exists(COUNTS_FILE):
        print(f"downloading {COUNTS_URL}")
        urllib.request.urlretrieve(COUNTS_URL, COUNTS_FILE)
    X = pd.read_csv(COUNTS_FILE, index_col=0)
    meta = pd.read_csv(META_FILE)

    # The matrix columns are unpadded (cfs_cfrna_1); the GEO metadata subject
    # IDs are padded (cfs_cfrna_001), and the numbering runs 1-272 with gaps.
    # Joining on the string matches only 108 of 168 and silently mislabels the
    # rest. Join on the integer instead.
    meta["subject"] = meta["title"].str.extract(r"subject:\s*(\S+?),")
    meta["n"] = meta["subject"].str.extract(r"_(\d+)$").astype(int)
    num2col = {int(c.rsplit("_", 1)[1]): c for c in X.columns}
    meta["col"] = meta["n"].map(num2col)
    assert meta["col"].notna().all(), "unmatched samples"
    assert meta["col"].nunique() == len(meta), "column reused"

    X = X[meta["col"].tolist()]
    y = (meta["phenotype"] == "case").astype(int).values
    # independent check: the free-text title must agree with the label
    agree = meta.apply(
        lambda r: ("ME/CFS patient" in r["title"]) == (r["phenotype"] == "case"), axis=1)
    assert agree.all(), "title and phenotype label disagree"

    print(f"loaded {X.shape[0]:,} genes x {X.shape[1]} participants "
          f"({y.sum()} case, {(1 - y).sum()} control)")
    return X, y, meta


def normalise(X):
    raw = X.values.astype(float)
    logcpm = np.log1p(raw / raw.sum(axis=0) * 1e6)      # per-sample, fit-free
    lg = np.log(raw + 0.5)
    sf = np.exp(np.median(lg - lg.mean(axis=1, keepdims=True), axis=0))
    return raw, logcpm, raw / sf                         # counts, log-CPM, normalised


def boot_ci(yt, sc, n=2000, seed=0):
    r = np.random.default_rng(seed)
    yt, sc = np.asarray(yt), np.asarray(sc)
    a = [roc_auc_score(yt[i], sc[i])
         for i in (r.integers(0, len(yt), len(yt)) for _ in range(n))
         if len(np.unique(yt[i])) == 2]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if a else (np.nan, np.nan)


# ----------------------------------------------------------------- models

def pipe(est):
    return Pipeline([("s", StandardScaler()), ("m", est)])


GENERIC = {
    "logreg_l2": lambda: pipe(LogisticRegression(C=0.01, max_iter=5000)),
    "rf": lambda: RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1),
    "histgb": lambda: HistGradientBoostingClassifier(random_state=0),
}

# the 13 families used to reproduce the paper's search, matching its list as
# closely as scikit-learn allows
FAMILIES = {
    "glmnet_lasso": lambda: pipe(LogisticRegression(penalty="l1", solver="liblinear",
                                                    C=0.1, max_iter=5000)),
    "glmnet_ridge": lambda: pipe(LogisticRegression(C=0.1, max_iter=5000)),
    "svm_lin": lambda: pipe(SVC(kernel="linear", probability=True, random_state=0)),
    "svm_rbf": lambda: pipe(SVC(kernel="rbf", probability=True, random_state=0)),
    "rf": lambda: RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    "extratrees": lambda: ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    "nnet": lambda: pipe(MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000,
                                       random_state=0)),
    "lda": lambda: pipe(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    "pam": lambda: pipe(CalibratedClassifierCV(NearestCentroid(shrink_threshold=0.5), cv=3)),
    "c5_tree": lambda: GradientBoostingClassifier(random_state=0),
    "knn": lambda: pipe(KNeighborsClassifier(n_neighbors=11)),
    "naive_bayes": lambda: pipe(GaussianNB()),
    "rpart": lambda: DecisionTreeClassifier(random_state=0),
}


def cv_auc(Xm, ym, models=GENERIC, seeds=SEEDS, k=5):
    """Stratified k-fold. One sample per participant, so folds are
    participant-level by construction and the BioMapAI failure mode
    cannot arise here."""
    out = {}
    for name, mk in models.items():
        per_seed = []
        for sd in seeds:
            oof = np.zeros(len(ym))
            for tr, te in StratifiedKFold(k, shuffle=True, random_state=sd).split(Xm, ym):
                m = mk()
                m.fit(Xm[tr], ym[tr])
                oof[te] = m.predict_proba(Xm[te])[:, 1]
            per_seed.append(roc_auc_score(ym, oof))
        out[name] = (float(np.mean(per_seed)), float(np.std(per_seed)), per_seed)
    return out


# ----------------------------------------------------------------- analyses

def depth_baseline(raw, y, site, out="results/gse293840_depth_baseline.csv"):
    """Does total sequencing depth alone predict diagnosis? Two-sided: an AUC
    below 0.5 means cases were sequenced less deeply, and is also shown flipped."""
    depth, y, site = raw.sum(axis=0), np.asarray(y), np.asarray(site)
    rows = []
    for name in ["all sites", *np.unique(site)]:
        k = np.ones(len(y), bool) if name == "all sites" else site == name
        a, b = depth[k][y[k] == 1], depth[k][y[k] == 0]
        auc = roc_auc_score(y[k], depth[k])
        rows.append({"scope": name, "case": len(a), "ctrl": len(b),
                     "median_depth_case": np.median(a), "median_depth_ctrl": np.median(b),
                     "auc": round(auc, 4), "auc_either_direction": round(max(auc, 1 - auc), 4),
                     "p_two_sided": round(stats.mannwhitneyu(a, b).pvalue, 5)})
    D = pd.DataFrame(rows)
    D.to_csv(out, index=False)
    print("\n=== sequencing depth alone ===\n" + D.to_string(index=False))
    return D


def confounds(meta, y):
    print("\n=== phenotype confounding ===")
    for v in ["batch", "test site", "sex"]:
        ct = pd.crosstab(meta[v], meta["phenotype"])
        _, p, _, _ = stats.chi2_contingency(ct[["case", "control"]])
        print(f"\n  phenotype x {v}  (chi2 p = {p:.4g})")
        print(ct.to_string())

    site = meta["test site"].values
    rate = pd.Series(y, index=site).groupby(level=0).mean()
    score = np.array([rate[s] for s in site])
    auc = roc_auc_score(y, score)
    lo, hi = boot_ci(y, score)
    print(f"\n  SITE-ONLY BASELINE: AUC {auc:.3f} [{lo:.3f}, {hi:.3f}] "
          f"-- the floor any model must beat")
    return auc


def generic_benchmarks(logcpm, raw, y, site, out_prefix="results/gse293840"):
    keep = (raw >= 10).sum(axis=1) >= 0.2 * raw.shape[1]
    L = logcpm[keep].T
    print(f"\n=== generic models ({keep.sum():,} genes) ===")

    print("\n  1. pooled, all participants")
    pool = cv_auc(L, y)
    for n, (m, s, _) in pool.items():
        print(f"     {n:10} AUC {m:.3f} +/- {s:.3f}")

    mi = site == "Ithaca, NY"
    print(f"\n  2. Ithaca only (n={mi.sum()}, {y[mi].sum()} case / {(1-y[mi]).sum()} control)")
    ith = cv_auc(L[mi], y[mi])
    for n, (m, s, _) in ith.items():
        print(f"     {n:10} AUC {m:.3f} +/- {s:.3f}")

    print("\n  3. leave-one-site-out")
    rows = []
    for s in pd.unique(site):
        te = site == s
        if len(np.unique(y[te])) < 2:
            continue
        row = {"site": s, "n_test": int(te.sum()), "case": int(y[te].sum()),
               "ctrl": int((1 - y[te]).sum())}
        for n, mk in GENERIC.items():
            m = mk()
            m.fit(L[~te], y[~te])
            row[n] = roc_auc_score(y[te], m.predict_proba(L[te])[:, 1])
        rows.append(row)
    loso = pd.DataFrame(rows)
    print(loso.round(3).to_string(index=False))
    loso.to_csv(f"{out_prefix}_loso_results.csv", index=False)

    summary = [{"scope": sc, "model": n, "auc_mean": round(m, 4), "auc_sd": round(s, 4),
                "seeds": ";".join(f"{x:.4f}" for x in a)}
               for sc, res in [("pooled_168", pool), ("ithaca_only_108", ith)]
               for n, (m, s, a) in res.items()]
    pd.DataFrame(summary).to_csv(f"{out_prefix}_cv_results.csv", index=False)
    return L


def replicate_search(logcpm, norm, y, meta, n_splits=100, out_prefix="results/gse293840"):
    """The paper's design: Monte Carlo 70/30 splits balanced on phenotype, sex
    and test site, with differential-expression feature selection inside each
    training set. Reports the whole distribution rather than its maximum."""
    sex, site = meta["sex"].values, meta["test site"].values
    strat = np.array([f"{a}|{b}|{c}" for a, b, c in zip(y, sex, site)])
    vc = pd.Series(strat).value_counts()
    strat = np.where(pd.Series(strat).map(vc).values < 2, "rare", strat)

    def select(tr):
        cand = norm[:, tr].mean(axis=1) > 50          # DESeq2-style base mean
        a = logcpm[np.ix_(cand, tr[y[tr] == 1])]
        b = logcpm[np.ix_(cand, tr[y[tr] == 0])]
        with np.errstate(all="ignore"):
            _, p = stats.ttest_ind(a, b, axis=1, equal_var=False)
        return np.where(cand)[0][np.nan_to_num(p, nan=1.0) < 0.001]

    print(f"\n=== replicating the paper's search: "
          f"{len(FAMILIES)} families x {n_splits} splits ===")
    rows = []
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.30, random_state=0)
    for i, (tr, te) in enumerate(sss.split(np.zeros(len(y)), strat)):
        idx = select(tr)
        if len(idx) < 3:
            continue
        Z = logcpm[idx].T
        for name, mk in FAMILIES.items():
            try:
                m = mk()
                m.fit(Z[tr], y[tr])
                rows.append({"iter": i, "family": name, "n_genes": len(idx),
                             "auc": roc_auc_score(y[te], m.predict_proba(Z[te])[:, 1]),
                             "auc_train": roc_auc_score(y[tr], m.predict_proba(Z[tr])[:, 1])})
            except Exception:
                pass
        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1}/{n_splits}")

    A = pd.DataFrame(rows)
    A.to_csv(f"{out_prefix}_replication_all_families.csv", index=False)
    a = A["auc"].values
    per = A.groupby("family")["auc"].agg(["mean", "std", "max"]).sort_values("mean")
    print("\n" + per.round(3).to_string())
    print(f"\n  ALL {len(a)} FITS:  mean {a.mean():.3f}  median {np.median(a):.3f}  "
          f"MAX {a.max():.3f}")
    best = A.loc[A["auc"].idxmax()]
    print(f"  best single fit: {best['family']} on split {int(best['iter'])}, "
          f"AUC {best['auc']:.3f}")
    print(f"  fits >= 0.81: {(a >= 0.81).sum()} of {len(a)} "
          f"({100 * (a >= 0.81).mean():.1f}%)   [paper reports 0.81]")
    print(f"  mean training AUC across the same fits: {A['auc_train'].mean():.3f}")
    return A


def main():
    X, y, meta = load()
    raw, logcpm, norm = normalise(X)
    confounds(meta, y)
    depth_baseline(raw, y, meta["test site"].values)
    generic_benchmarks(logcpm, raw, y, meta["test site"].values)
    replicate_search(logcpm, norm, y, meta)
    print("\ndone. See reports/REPORT_GSE293840.md for the written findings.")


if __name__ == "__main__":
    main()
