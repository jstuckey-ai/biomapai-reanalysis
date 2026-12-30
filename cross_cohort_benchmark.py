#!/usr/bin/env python3
"""
cross_cohort_benchmark.py — a leakage-proof ME/CFS gut-microbiome benchmark.

Pools three public cohorts that were all processed with MetaPhlAn4, so their
species tables share a feature space and need no harmonisation:

  Jackson     BioMapAI's own cohort (Xiong et al., Nature Medicine 2025)
  Columbia    Cell Host & Microbe 2023
  Raijmakers  ME/CFS, healthy volunteers, and Q-fever fatigue syndrome

All three ship inside the BioMapAI repository and are downloaded on first run.

Three evaluations
-----------------
1. LEAVE-ONE-COHORT-OUT   train on two cohorts, test on the third. Different
                          people, sites and sequencing runs, so repeat-sample
                          leakage is structurally impossible. This is the headline.

2. WITHIN-COHORT          Jackson only, sample-level vs participant-level folds.
                          Shows the leakage gap for comparison.

3. SPECIFICITY (QFS)      Train on ME/CFS vs healthy, then score Raijmakers'
                          Q-fever fatigue samples. If they score like ME/CFS,
                          the model detects fatigue or illness in general rather
                          than ME/CFS specifically.

Usage
-----
    python cross_cohort_benchmark.py                 # full run
    python cross_cohort_benchmark.py --boot 200      # fewer bootstrap draws (faster)
"""
import argparse, os, re, urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import (StratifiedKFold, StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.metrics import roc_auc_score

RAW = "https://raw.githubusercontent.com/ohlab/BioMapAI/main/"
FILES = {
    "jackson_species":  "data/metagenomics/metaphlan4_species_full.csv",
    "jackson_meta":     "data/metadata/Metadata_061523.csv",
    "columbia_species": "data/indenpendent_cohorts/columbia/metaphlan4_species_full.csv",
    "columbia_meta":    "data/indenpendent_cohorts/columbia/SraRunTable.txt",
    "raij_species":     "data/indenpendent_cohorts/Raijmakers/metaphlan4_species_full.csv",
}


def fetch(d="./cohort_data"):
    os.makedirs(d, exist_ok=True)
    paths = {}
    for k, rel in FILES.items():
        dest = os.path.join(d, os.path.basename(rel))
        if k == "columbia_species":
            dest = os.path.join(d, "columbia_" + os.path.basename(rel))
        elif k == "raij_species":
            dest = os.path.join(d, "raijmakers_" + os.path.basename(rel))
        if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
            print(f"  downloading {os.path.basename(rel)} ...", end="", flush=True)
            urllib.request.urlretrieve(RAW + rel, dest)
            print(f" {os.path.getsize(dest)/1e6:.1f} MB", flush=True)
        paths[k] = dest
    return paths


def clr(X, eps=1e-6):
    """Centred log-ratio: the standard transform for compositional abundances."""
    L = np.log(X.values + eps)
    return pd.DataFrame(L - L.mean(axis=1, keepdims=True), index=X.index, columns=X.columns)


def load(paths):
    rd = lambda p, **kw: pd.read_csv(p, low_memory=False, **kw)
    j = rd(paths["jackson_species"], index_col=0)
    jm = rd(paths["jackson_meta"], index_col=0)
    c = rd(paths["columbia_species"], index_col=0)
    cm = rd(paths["columbia_meta"], index_col=0)
    r = rd(paths["raij_species"], index_col=0)

    shared = sorted(set(j.index.astype(str)) & set(c.index.astype(str)) & set(r.index.astype(str)))
    prep = lambda df: df.apply(pd.to_numeric, errors="coerce").reindex(shared).T.fillna(0.0)

    Xj = prep(j)
    yj_all = jm["study_ptorhc"].map({"MECFS": 1, "Control": 0})
    ids = Xj.index.intersection(yj_all.dropna().index)
    Xj, yj, gj = Xj.loc[ids], yj_all.loc[ids].astype(int), jm["sample_id_tp1"].loc[ids]

    Xc = prep(c)
    yc_all = cm["sampletype"].map({"Case": 1, "Control": 0})
    ids = Xc.index.intersection(yc_all.dropna().index)
    Xc, yc = Xc.loc[ids], yc_all.loc[ids].astype(int)
    gc = pd.Series(Xc.index, index=Xc.index)

    Xr_all = prep(r)
    pre = pd.Series([re.sub(r"\d+$", "", s) for s in Xr_all.index], index=Xr_all.index)
    Xq = Xr_all[pre == "QFS"]                       # Q-fever fatigue, held aside
    m = pre.isin(["CFS", "HV"])
    Xr, yr = Xr_all[m], (pre[m] == "CFS").astype(int)
    gr = pd.Series(Xr.index, index=Xr.index)

    coh = {"Jackson": (clr(Xj), yj, gj),
           "Columbia": (clr(Xc), yc, gc),
           "Raijmakers": (clr(Xr), yr, gr)}
    return coh, clr(Xq), shared


def models(seed=0):
    return {
        "logreg": make_pipeline(StandardScaler(),
                                LogisticRegression(C=0.1, max_iter=4000, random_state=seed)),
        "rf":     RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
        "gbdt":   GradientBoostingClassifier(random_state=seed),
    }


def boot_ci(y, p, n=1000, seed=0):
    """Bootstrap 95% CI for AUC by resampling the test set."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y); p = np.asarray(p); out = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if out else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    print("data:")
    coh, Xq, shared = load(fetch())
    for k, (X, y, g) in coh.items():
        print(f"  {k:11} {X.shape[0]:>4} samples  {g.nunique():>4} participants  "
              f"{int(y.sum()):>3} case / {int((1-y).sum()):>3} control")
    print(f"  Q-fever fatigue (held aside): {Xq.shape[0]} samples")
    print(f"  shared species: {len(shared)}")

    rows = []
    print("\n=== 1. LEAVE-ONE-COHORT-OUT ===")
    for test in coh:
        tr = [k for k in coh if k != test]
        Xtr = pd.concat([coh[k][0] for k in tr]); ytr = pd.concat([coh[k][1] for k in tr])
        Xte, yte = coh[test][0], coh[test][1]
        for mn in ["logreg", "rf", "gbdt"]:
            aucs, pmean = [], np.zeros(len(yte))
            for s in args.seeds:
                m = models(s)[mn]
                m.fit(Xtr.values, ytr.values)
                p = m.predict_proba(Xte.values)[:, 1]
                aucs.append(roc_auc_score(yte, p)); pmean += p
                if mn == "logreg":
                    break                      # deterministic
            pmean /= len(aucs)
            lo, hi = boot_ci(yte, pmean, args.boot)
            rows.append(dict(eval="loco", test_cohort=test, model=mn,
                             auc=float(np.mean(aucs)), lo=lo, hi=hi,
                             n_test=len(yte), n_train=len(ytr), n_seeds=len(aucs)))
            print(f"  test={test:11} {mn:7} AUC={np.mean(aucs):.3f} [{lo:.3f},{hi:.3f}]  "
                  f"(train {len(ytr)}, test {len(yte)})")

    print("\n=== 2. WITHIN-COHORT (Jackson) ===")
    Xj, yj, gj = coh["Jackson"]
    for mn in ["logreg", "rf", "gbdt"]:
        m = models(0)[mn]
        ps = cross_val_predict(m, Xj.values, yj.values, method="predict_proba",
                               cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
        pp = cross_val_predict(m, Xj.values, yj.values, groups=gj.values, method="predict_proba",
                               cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))[:, 1]
        a_s, a_p = roc_auc_score(yj, ps), roc_auc_score(yj, pp)
        lo, hi = boot_ci(yj, pp, args.boot)
        rows.append(dict(eval="within_sample", test_cohort="Jackson", model=mn, auc=a_s,
                         lo=np.nan, hi=np.nan, n_test=len(yj), n_train=0, n_seeds=1))
        rows.append(dict(eval="within_participant", test_cohort="Jackson", model=mn, auc=a_p,
                         lo=lo, hi=hi, n_test=len(yj), n_train=0, n_seeds=1))
        print(f"  {mn:7} sample-split {a_s:.3f}   participant-split {a_p:.3f} [{lo:.3f},{hi:.3f}]"
              f"   leakage gap {a_s-a_p:+.3f}")

    print("\n=== 3. SPECIFICITY: does the model just detect 'fatigued'? ===")
    Xtr = pd.concat([coh[k][0] for k in coh]); ytr = pd.concat([coh[k][1] for k in coh])
    for mn in ["logreg", "rf", "gbdt"]:
        m = models(0)[mn]; m.fit(Xtr.values, ytr.values)
        pq = m.predict_proba(Xq.values)[:, 1]
        hv = coh["Raijmakers"][0][coh["Raijmakers"][1] == 0]
        cf = coh["Raijmakers"][0][coh["Raijmakers"][1] == 1]
        phv, pcf = m.predict_proba(hv.values)[:, 1], m.predict_proba(cf.values)[:, 1]
        u, pu = stats.mannwhitneyu(pq, phv)
        rows.append(dict(eval="qfs_specificity", test_cohort="Raijmakers-QFS", model=mn,
                         auc=float(np.mean(pq)), lo=np.nan, hi=np.nan,
                         n_test=len(pq), n_train=len(ytr), n_seeds=1))
        print(f"  {mn:7} mean ME/CFS score  QFS={pq.mean():.3f}  healthy={phv.mean():.3f}  "
              f"ME/CFS={pcf.mean():.3f}   QFS vs healthy p={pu:.3g}")
    print("  (in-sample for training cohorts; read as a direction, not a clean estimate)")

    R = pd.DataFrame(rows)
    R.to_csv("results/cross_cohort_results.csv", index=False)
    print("\nwrote cross_cohort_results.csv")


if __name__ == "__main__":
    main()
