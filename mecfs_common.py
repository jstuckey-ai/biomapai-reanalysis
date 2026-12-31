"""Shared helpers: GEO download, leakage-safe cross-validation, cluster bootstrap and
group-level permutation tests. Used by every gse*.py and biomapai_*.py script here."""
import gzip, os, urllib.request
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/"
SEEDS = (0, 1, 2)


def fetch(url, data_dir):
    os.makedirs(data_dir, exist_ok=True)
    dest = os.path.join(data_dir, os.path.basename(url))
    if not (os.path.exists(dest) and os.path.getsize(dest)):
        print("downloading", url, flush=True)
        urllib.request.urlretrieve(url, dest + ".part")
        os.replace(dest + ".part", dest)
    return dest


def series_matrix(path):
    """Return (sample metadata, expression) from a GEO series matrix file."""
    rows, skip, titles = {}, 0, None
    clean = lambda l: [x.strip().strip('"') for x in l.rstrip("\n").split("\t")]
    with gzip.open(path, "rt") as h:
        for i, line in enumerate(h):
            if line.startswith("!Sample_title"): titles = clean(line)[1:]
            elif line.startswith("!Sample_geo_accession"): gsm = clean(line)[1:]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = clean(line)[1:]
                key = next(v.split(":")[0] for v in vals if ":" in v)
                rows[key.strip()] = [v.split(":", 1)[1].strip() if ":" in v else "" for v in vals]
            elif line.startswith("!series_matrix_table_begin"):
                skip = i + 1; break
    meta = pd.DataFrame(rows, index=gsm); meta["title"] = titles
    X = pd.read_csv(path, sep="\t", skiprows=skip, index_col=0, comment="!", low_memory=False)
    return meta, X.dropna(how="any")


# ---------------------------------------------------------------- models
def lr_scores(Xtr, ytr, Xte, C=0.01, balanced=False):
    """L2 logistic regression on training-fold-standardised features.
    Solved in the sample space (exactly equivalent when features >> samples)."""
    Xtr, Xte = Xtr.astype(np.float32), Xte.astype(np.float32)      # twice as fast, same AUCs
    mu, sd = Xtr.mean(0), Xtr.std(0); k = sd > 1e-6
    Z, T = (Xtr[:, k] - mu[k]) / sd[k], (Xte[:, k] - mu[k]) / sd[k]
    if Z.shape[1] > Z.shape[0]:
        s, U = np.linalg.eigh((Z @ Z.T).astype(float)); keep = s > s.max() * 1e-6
        s, U = s[keep], U[:, keep]; r = np.sqrt(s)
        Z, T = U * r, (T @ Z.T) @ U / r
    m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced" if balanced else None)
    return m.fit(Z, ytr).decision_function(T)


def scores(model, Xtr, ytr, Xte, seed=0, n_jobs=-1):
    if model == "logreg": return lr_scores(Xtr, ytr, Xte)
    m = (RandomForestClassifier(300, random_state=seed, n_jobs=n_jobs) if model == "rf"
         else HistGradientBoostingClassifier(random_state=seed))
    return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def oof(model, X, y, groups=None, seeds=SEEDS, k=5, n_jobs=-1):
    """Out-of-fold scores, one row per seed. groups=None gives sample-level folds."""
    P = np.zeros((len(seeds), len(y)))
    for a, s in enumerate(seeds):
        cv = (StratifiedKFold(k, shuffle=True, random_state=s).split(X, y) if groups is None else
              StratifiedGroupKFold(k, shuffle=True, random_state=s).split(X, y, groups))
        for tr, te in cv: P[a, te] = scores(model, X[tr], y[tr], X[te], s, n_jobs)
    return P


def mean_auc(y, P): return float(np.mean([roc_auc_score(y, p) for p in P]))


def cluster_ci(y, P, groups, n=2000, seed=0):
    """Bootstrap whole participants (or pairs) and recompute the SAME statistic as the
    point estimate, so the interval describes the number it is printed beside."""
    r = np.random.default_rng(seed); u, gi = np.unique(groups, return_inverse=True)
    idx = [np.where(gi == i)[0] for i in range(len(u))]; out = []
    for _ in range(n):
        i = np.concatenate([idx[j] for j in r.integers(0, len(u), len(u))])
        if len(np.unique(y[i])) == 2: out.append(mean_auc(y[i], P[:, i]))
    return np.percentile(out, [2.5, 97.5])


def permute_groups(y, groups, rng):
    """Shuffle labels between participants; every sample of a person moves together."""
    u, first, gi = np.unique(groups, return_index=True, return_inverse=True)
    return rng.permutation(y[first])[gi]


def perm_p(obs, null):
    """One-sided p with the +1 correction, so it is never reported as zero."""
    null = np.asarray(null); return (1 + (null >= obs).sum()) / (1 + len(null))


def group_perm(model, X, y, groups, n, seeds=SEEDS):
    f = lambda b: (lambda yp: mean_auc(yp, oof(model, X, yp, groups, seeds, n_jobs=1)))(
        permute_groups(y, groups, np.random.default_rng(10_000 + b)))
    return np.array(Parallel(n_jobs=-1)(delayed(f)(b) for b in range(n)))
