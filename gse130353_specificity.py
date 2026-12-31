"""GSE130353: ME/CFS, Q-fever fatigue (QFS), Q-fever seropositive controls without fatigue
(PQ) and healthy controls (HC). Monocyte RNA-seq, 10 people per group.

Asks (1) whether the groups separate, and (2) whether sequencing depth alone separates them.
Feature sets: 'log_mu_all'  MMSEQ log expression, every gene (the draft's 56,625)
              'log_mu_expr' the same values, expressed genes only
              'thinned'     counts randomly thinned to one common depth, then log2 CPM
Statistic: AUC averaged over folds, repeated stratified 5-fold. Null: label shuffles."""
import argparse, glob, os, re, tarfile, gzip
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from mecfs_common import GEO, fetch, lr_scores, perm_p, scores

PAIRS = [("CFS","HC"),("QFS","HC"),("PQ","HC"),("QFS","PQ"),("CFS","PQ"),("CFS","QFS")]

def load(d):
    tar = fetch(GEO + "GSE130nnn/GSE130353/suppl/GSE130353_RAW.tar", d)
    q = os.path.join(d, "gse130353")
    if len(glob.glob(q + "/*.gz")) < 40:
        os.makedirs(q, exist_ok=True)
        with tarfile.open(tar) as t: t.extractall(q, filter="data")
    S, mu, hits = [], {}, {}
    for f in sorted(glob.glob(q + "/*.gz")):
        m = re.match(r"GSM\d+_([A-Z]+)(\d+)_RNAseq_(\d+)", os.path.basename(f))
        g = {"CSF": "CFS"}.get(m[1], m[1]); i = g + m[2]        # GEO spells two CFS ids "CSF"
        with gzip.open(f, "rt") as h: depth = int(h.readline().split(":")[1])
        t = pd.read_csv(f, sep="\t", comment="#", index_col=0)
        mu[i], hits[i] = t["log_mu"], t["unique_hits"]
        S.append((i, g, "A" if int(m[3]) < 13000 else "B", depth))
    return pd.DataFrame(S, columns=["id","group","batch","mapped"]).set_index("id"), pd.DataFrame(mu), pd.DataFrame(hits)

def thin(H, depth, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({c: r.multivariate_hypergeometric(H[c].values.astype(np.int64), depth, method="marginals")
                         for c in H}, index=H.index)

def stat(model, X, y, reps, n_jobs=1):
    return np.mean([roc_auc_score(y[te], scores(model, X[tr], y[tr], X[te], r, n_jobs))
                    for r in range(reps) for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y)])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="geo_data"); ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--out", default="results/gse130353_results.csv")
    a = ap.parse_args(); S, MU, H = load(a.data_dir)
    T = thin(H, int(H.sum().min())); cpm = lambda C: np.log2(C / C.sum() * 1e6 + 1)
    F = {"log_mu_all": MU, "log_mu_expr": MU[(H >= 10).mean(axis=1) >= .5], "thinned": cpm(T)[(T >= 5).mean(axis=1) >= .5]}
    print(S.groupby("group").mapped.median(), "\n", pd.crosstab(S.group, S.batch), "\n", {k: len(v) for k, v in F.items()})
    rows = []
    for p, n in PAIRS:
        i = S.index[S.group.isin([p, n])]; y = (S.group[i] == p).astype(int).values
        d = roc_auc_score(y, S.mapped[i]); dr = np.random.default_rng(0)
        dn = [abs(roc_auc_score(dr.permutation(y), S.mapped[i]) - .5) for _ in range(a.perms)]
        rows.append(dict(comparison=f"{p} vs {n}", features="depth_only", model="rank", auc=max(d, 1-d), null_mean=.5, null_sd=np.nan,
                         p=perm_p(abs(d-.5), dn)))                       # two-sided
        for k, D in F.items():
            X = D[i].T.values.astype(float); o = stat("logreg", X, y, a.reps)
            N = a.perms if k != "log_mu_all" else max(199, a.perms // 5)     # all-gene fits are slow
            nul = Parallel(n_jobs=-1)(delayed(lambda b: stat("logreg", X, np.random.default_rng(b).permutation(y), a.reps))(b) for b in range(N))
            rows.append(dict(comparison=f"{p} vs {n}", features=k, model="logreg", auc=o, null_mean=np.mean(nul), null_sd=np.std(nul), p=perm_p(o, nul), n_perm=N))
            rows.append(dict(comparison=f"{p} vs {n}", features=k, model="rf", auc=stat("rf", X, y, a.reps, -1)))
        print(pd.DataFrame(rows[-7:]).round(3).to_string(index=False), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); pd.DataFrame(rows).to_csv(a.out, index=False)
if __name__ == "__main__": main()
