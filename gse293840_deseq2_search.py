"""
Plasma cell-free RNA in ME/CFS (GSE293840): the model search with DESeq2 selection.

This is the DESeq2 version of `replicate_search` in gse293840_cfrna_benchmark.py.
Splits, model families and features are the same. Only the way genes are chosen
inside each training set differs: a negative-binomial Wald test (PyDESeq2)
instead of a Welch t-test.

Selection, inside each training set only:
  1. keep genes whose mean median-of-ratios normalised count is above 50
  2. fit PyDESeq2 with design ~condition (case vs control)
  3. keep genes with raw Wald p < 0.001

History: the script that first produced
results/gse293840_replication_deseq2_100.csv was lost. This one was rewritten
from the saved results. By default it compares itself with that file and writes
its own fits to results/gse293840_replication_deseq2_rerun.csv, so the original
results are never overwritten.

    pip install pydeseq2
    python gse293840_deseq2_search.py [--splits 100] [--workers 8]
"""

import argparse
import contextlib
import io
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")                       # one thread per worker

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from gse293840_cfrna_benchmark import FAMILIES, load, normalise

SAVED = "results/gse293840_replication_deseq2_100.csv"
OUT = "results/gse293840_replication_deseq2_rerun.csv"
MIN_BASE_MEAN, MAX_P = 50, 0.001


def make_splits(y, meta, n_splits):
    """70/30 splits balanced on phenotype, sex and test site, as in replicate_search."""
    sex, site = meta["sex"].values, meta["test site"].values
    strat = np.array([f"{a}|{b}|{c}" for a, b, c in zip(y, sex, site)])
    vc = pd.Series(strat).value_counts()
    strat = np.where(pd.Series(strat).map(vc).values < 2, "rare", strat)
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.30, random_state=0)
    return list(sss.split(np.zeros(len(y)), strat))


def deseq2_pvalues(counts, y):
    """Wald p-values for case vs control. counts: samples x genes, integers."""
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    names = [f"s{j}" for j in range(len(y))]
    C = pd.DataFrame(counts, index=names, columns=[f"g{j}" for j in range(counts.shape[1])])
    M = pd.DataFrame({"condition": np.where(y == 1, "case", "control")}, index=names)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        d = DeseqDataSet(counts=C, metadata=M, design="~condition", quiet=True, n_cpus=1)
        d.deseq2()
        s = DeseqStats(d, contrast=["condition", "case", "control"], quiet=True, n_cpus=1)
        s.summary()
    return s.results_df["pvalue"].reindex(C.columns).fillna(1.0).values


def one_split(job):
    warnings.filterwarnings("ignore")
    i, counts, Z, y, tr, te = job
    keep = deseq2_pvalues(counts, y[tr]) < MAX_P
    if keep.sum() < 3:
        return []
    Z = Z[:, keep]
    rows = []
    for name, make in FAMILIES.items():
        m = make()
        if "n_jobs" in m.get_params():
            m.set_params(n_jobs=1)
        m.fit(Z[tr], y[tr])
        rows.append({"iter": i, "family": name, "n_genes": int(keep.sum()),
                     "auc": roc_auc_score(y[te], m.predict_proba(Z[te])[:, 1]),
                     "auc_train": roc_auc_score(y[tr], m.predict_proba(Z[tr])[:, 1])})
    return rows


def describe(A, label):
    a, lasso = A["auc"], A[A["family"] == "glmnet_lasso"]
    print(f"{label:>10}: {len(a)} fits, mean {a.mean():.3f}, median {a.median():.3f}, "
          f"max {a.max():.3f} ({A.loc[a.idxmax(), 'family']}), >=0.81: {(a >= 0.81).sum()}, "
          f"LASSO training AUC {lasso['auc_train'].mean():.3f}, "
          f"median genes {A.groupby('iter')['n_genes'].first().median():.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    X, y, meta = load()
    y = np.asarray(y)
    raw, logcpm, norm = normalise(X)
    assert np.allclose(raw, np.round(raw)), "DESeq2 needs raw integer counts"
    tot = raw.sum(axis=0)
    print(f"counts per sample: {tot.min():,.0f} to {tot.max():,.0f}")

    def jobs():
        for i, (tr, te) in enumerate(make_splits(y, meta, a.splits)):
            cand = norm[:, tr].mean(axis=1) > MIN_BASE_MEAN
            yield (i, raw[np.ix_(cand, tr)].T.astype(int), logcpm[cand].T, y, tr, te)

    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for k, r in enumerate(pool.map(one_split, jobs()), 1):
            rows += r
            if k % 10 == 0:
                print(f"  ...{k}/{a.splits}", flush=True)
    A = pd.DataFrame(rows)
    A.to_csv(OUT, index=False)
    describe(A, "this run")
    print(A.groupby("family")["auc"].agg(["mean", "std", "max"])
          .sort_values("mean", ascending=False).round(3).to_string())

    if os.path.exists(SAVED):
        S = pd.read_csv(SAVED)
        describe(S, "saved")
        B = A.merge(S, on=["iter", "family"], suffixes=("", "_saved"))
        g = B.drop_duplicates("iter")
        d = (B["auc"] - B["auc_saved"]).abs()
        print(f"splits with the same number of genes: {(g.n_genes == g.n_genes_saved).sum()} of {len(g)}")
        print(f"fits with the same test AUC (to 1e-9): {(d < 1e-9).sum()} of {len(B)}; "
              f"largest difference {d.max():.3f}, mean {d.mean():.4f}")
        print(B.assign(d=d).groupby("family")["d"].agg(["mean", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()
