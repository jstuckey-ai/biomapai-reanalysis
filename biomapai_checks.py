"""BioMapAI inputs: (1) participant-level permutation tests for each layer, replacing t-tests over
folds, with an age + sex baseline; (2) does the combined model's score depend on choosing its
features on all the data? The combined test mirrors the authors' recipe: for each of 12 symptom
scores, take the top 30 features of the layer they used, ranked by linear SHAP from a ridge fit."""
import argparse, os
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from joblib import Parallel, delayed
from mecfs_common import SEEDS, cluster_ci, fetch, lr_scores, mean_auc, perm_p, permute_groups
URL = "https://raw.githubusercontent.com/ohlab/BioMapAI/main/codes/AI/input/"
LAYER_FOR_SCORE = ["immune"]*3 + ["metabolome"]*2 + ["immune"]*3 + ["specie", "kegg", "immune", "specie"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", default="biomapai_input")
    ap.add_argument("--perms", type=int, default=500); ap.add_argument("--out", default="results/biomapai_checks.csv")
    a = ap.parse_args(); rd = lambda n: pd.read_csv(fetch(URL + n, a.data_dir), index_col=0, low_memory=False)
    M, Y = rd("metadata.csv"), rd("score.csv").apply(pd.to_numeric, errors="coerce").fillna(0)
    L = {n: rd(n + ".csv").T.apply(pd.to_numeric, errors="coerce") for n in ["immune","quest","specie","kegg","metabolome","omics"]}
    L = {n: X.loc[X.index.intersection(Y.index)] for n, X in L.items()}; L = {n: X.fillna(X.median()) for n, X in L.items()}
    lab = lambda i: ((M.loc[i, "study_ptorhc"] == "MECFS").astype(int).values, M.loc[i, "sample_id_tp1"].values)
    demo = pd.DataFrame({"age": pd.to_numeric(M.age, errors="coerce"), "female": (M.gender == "Female").astype(float)})
    def run(X, y, g, seeds=SEEDS):
        P = np.zeros((len(seeds), len(y)))
        for s in seeds:
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g):
                P[s, te] = lr_scores(X[tr], y[tr], X[te], balanced=True)
        return P
    rows = []
    for n in ["age + sex", "immune", "quest", "specie", "kegg", "metabolome"]:
        D = demo.loc[Y.index.intersection(M.index)].fillna(demo.median()) if n == "age + sex" else L[n]
        y, g = lab(D.index); X = D.values.astype(float); P = run(X, y, g); o = mean_auc(y, P); lo, hi = cluster_ci(y, P, g)
        def f(b): yp = permute_groups(y, g, np.random.default_rng(b)); return mean_auc(yp, run(X, yp, g))
        N = np.array(Parallel(n_jobs=-1)(delayed(f)(b) for b in range(a.perms)))
        rows.append(dict(test="layer", name=n, auc=o, lo=lo, hi=hi, null_sd=N.std(), p=perm_p(o, N))); print(rows[-1], flush=True)
    ids = L["omics"].index
    for n in set(LAYER_FOR_SCORE): ids = ids.intersection(L[n].index)
    y, g = lab(ids); T = Y.loc[ids].values; A = {n: L[n].loc[ids].values.astype(float) for n in set(LAYER_FOR_SCORE)}
    def pick(r):
        out = {}
        for j, n in enumerate(LAYER_FOR_SCORE):
            X = A[n][r]; Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
            c = Ridge(alpha=X.shape[1]).fit(Z, T[r, j]).coef_
            out.setdefault(n, set()).update(np.argsort(-np.abs(c) * np.abs(Z).mean(0))[:30])
        return np.hstack([A[n][:, sorted(v)] for n, v in sorted(out.items())])
    allp = pick(np.arange(len(ids))); auth = L["omics"].loc[ids].values.astype(float); seeds = range(5); R = {k: np.zeros((5, len(y))) for k in ["authors' 154 features", "same recipe, picked on all data", "same recipe, picked inside each fold"]}
    for s in seeds:
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(allp, y, g):
            for k, X in zip(R, (auth, allp, pick(tr))): R[k][s, te] = lr_scores(X[tr], y[tr], X[te], balanced=True)
    for k, P in R.items():
        lo, hi = cluster_ci(y, P, g); rows.append(dict(test="combined", name=k, auc=mean_auc(y, P), lo=lo, hi=hi)); print(rows[-1], flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); pd.DataFrame(rows).to_csv(a.out, index=False)
if __name__ == "__main__": main()
