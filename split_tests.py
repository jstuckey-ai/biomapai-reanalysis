"""Sample-level versus participant-level (or pair-level) splitting in three public datasets.

  exercise  GSE128078  ME/CFS whole blood, 99 samples from 25 people
  fm        GSE67311   FIBROMYALGIA whole blood (not ME/CFS), 142 samples from 129 people
  twins     GSE16059   twin pairs, one affected and one not. Also runs a true within-pair test.

Intervals resample whole people (or pairs). p-values shuffle labels between people, or swap
labels within pairs for the twins."""
import argparse, os, re
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from mecfs_common import GEO, SEEDS, cluster_ci, fetch, group_perm, mean_auc, oof, perm_p, series_matrix

def exercise(d):
    meta, _ = series_matrix(fetch(GEO + "GSE128nnn/GSE128078/matrix/GSE128078_series_matrix.txt.gz", d))
    X = pd.read_csv(fetch(GEO + "GSE128nnn/GSE128078/suppl/GSE128078_FES_isoforms_FPKM.txt.gz", d), sep="\t", index_col=0)
    X = np.log2(X[meta.title.tolist()] + 1); X = X[(X > 1).mean(axis=1) >= .2]
    return X.T.values, (meta["disease state"] == "ME/CFS").astype(int).values, meta["individual identifier"].values

def fm(d):
    meta, X = series_matrix(fetch(GEO + "GSE67nnn/GSE67311/matrix/GSE67311_series_matrix.txt.gz", d))
    print("  also marked chronic fatigue syndrome:", (meta["chronic fatigue syndrome"] == "Yes").sum(), "of", len(meta), "samples")
    return X[meta.index].T.values.astype(float), (meta.diagnosis == "fibromyalgia").astype(int).values, meta.title.str.replace(r"_\d+$", "", regex=True).values

def twins(d, extra_controls=False):
    meta, X = series_matrix(fetch(GEO + "GSE16nnn/GSE16059/matrix/GSE16059_series_matrix.txt.gz", d))
    dx = meta["diagnonsis"]; pair = meta["twin pair"]                    # GEO's own spelling
    cfs = set(pair[dx == "CFS"]); keep = pair.isin(cfs) | (extra_controls & (dx == "unaffected"))
    return X[meta.index[keep]].T.values.astype(float), (dx[keep] == "CFS").astype(int).values, pair[keep].values

def within_pair(y, P, g):
    """Share of pairs in which the affected twin scores higher than the co-twin."""
    return np.mean([[p[(g == q) & (y == 1)][0] > p[(g == q) & (y == 0)][0] for q in np.unique(g)] for p in P])

def swap(y, g, r):
    y = y.copy()
    for q in np.unique(g):
        if r.random() < .5: y[g == q] = 1 - y[g == q]
    return y

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="geo_data")
    ap.add_argument("--perms", type=int, default=500); ap.add_argument("--out", default="results/split_tests_geo.csv")
    ap.add_argument("--models", nargs="+", default=["logreg", "rf"], help="add histgb if you have hours: it is very slow on full arrays"); a = ap.parse_args(); rows = []
    for name, (X, y, g) in {"exercise GSE128078": exercise(a.data_dir), "fibromyalgia GSE67311": fm(a.data_dir),
                            "twins, 32 pairs": twins(a.data_dir), "twins + 12 spare controls": twins(a.data_dir, True)}.items():
        print(f"\n{name}: {X.shape}, {len(set(g))} units, {y.sum()} cases", flush=True)
        for m in a.models:
            S, G = oof(m, X, y), oof(m, X, y, g); lo, hi = cluster_ci(y, G, g)
            r = dict(dataset=name, model=m, sample_level=mean_auc(y, S), grouped=mean_auc(y, G), lo=lo, hi=hi)
            is_pairs = name == "twins, 32 pairs"
            if is_pairs: r["within_pair"] = within_pair(y, G, g)
            if m == "logreg":
                if is_pairs:
                    def f(b):
                        yp = swap(y, g, np.random.default_rng(b)); Q = oof(m, X, yp, g, n_jobs=1)
                        return mean_auc(yp, Q), within_pair(yp, Q, g)
                    N = np.array(Parallel(n_jobs=-1)(delayed(f)(b) for b in range(a.perms)))
                    r.update(p=perm_p(r["grouped"], N[:, 0]), null_sd=N[:, 0].std(), p_within_pair=perm_p(r["within_pair"], N[:, 1]))
                elif "spare" not in name:
                    N = group_perm(m, X, y, g, a.perms); r.update(p=perm_p(r["grouped"], N), null_sd=N.std())
            rows.append(r); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); pd.DataFrame(rows).to_csv(a.out, index=False)   # save as we go
            print(pd.DataFrame([r]).round(3).to_string(index=False), flush=True)
if __name__ == "__main__": main()
