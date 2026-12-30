#!/usr/bin/env python3
"""
specificity_test.py — is the gut-microbiome signal specific to ME/CFS, or does it
just mark post-infectious fatigue?

Design
------
TRAIN on Jackson + Columbia only (ME/CFS vs control).
TEST on the Raijmakers cohort, which is held out ENTIRELY, and contains three groups:

    CFS  (49)  ME/CFS
    HV   (44)  healthy volunteers
    QFS  (31)  Q-fever fatigue syndrome -- a different post-infectious fatiguing illness

Because the whole cohort is unseen, its batch and site effects are unseen too.

The three numbers that matter
-----------------------------
    AUC(CFS vs HV)   does the model work at all on an unseen cohort?
    AUC(QFS vs HV)   does it flag Q-fever fatigue as diseased?
    AUC(CFS vs QFS)  CAN IT TELL ME/CFS FROM ANOTHER POST-INFECTIOUS FATIGUE?

If the third is near 0.5 while the first two are high, the signal is
post-infectious fatigue, not ME/CFS.

Usage:  python specificity_test.py [--boot 2000] [--seeds 0 1 2 3 4]
"""
import argparse, os, re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

from cross_cohort_benchmark import fetch, clr, FILES


def load_groups():
    p = fetch()
    rd = lambda k, **kw: pd.read_csv(p[k], low_memory=False, **kw)
    j, jm = rd("jackson_species", index_col=0), rd("jackson_meta", index_col=0)
    c, cm = rd("columbia_species", index_col=0), rd("columbia_meta", index_col=0)
    r = rd("raij_species", index_col=0)

    shared = sorted(set(j.index.astype(str)) & set(c.index.astype(str)) & set(r.index.astype(str)))
    prep = lambda df: df.apply(pd.to_numeric, errors="coerce").reindex(shared).T.fillna(0.0)

    Xj = prep(j)
    yj = jm["study_ptorhc"].map({"MECFS": 1, "Control": 0})
    i = Xj.index.intersection(yj.dropna().index); Xj, yj = Xj.loc[i], yj.loc[i].astype(int)

    Xc = prep(c)
    yc = cm["sampletype"].map({"Case": 1, "Control": 0})
    i = Xc.index.intersection(yc.dropna().index); Xc, yc = Xc.loc[i], yc.loc[i].astype(int)

    Xr = prep(r)
    pre = pd.Series([re.sub(r"\d+$", "", s) for s in Xr.index], index=Xr.index)
    groups = {g: clr(Xr[pre == g]) for g in ["CFS", "HV", "QFS"]}

    Xtr = pd.concat([clr(Xj), clr(Xc)])
    ytr = pd.concat([yj, yc])
    return Xtr, ytr, groups, len(shared)


def boot_auc(a, b, n=2000, seed=0):
    """AUC of scores a (positives) vs b (negatives), with bootstrap 95% CI."""
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    s = np.r_[a, b]
    point = roc_auc_score(y, s)
    rng = np.random.RandomState(seed); out = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        out.append(roc_auc_score(y[i], s[i]))
    return point, np.percentile(out, 2.5), np.percentile(out, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    Xtr, ytr, G, nfeat = load_groups()
    print(f"TRAIN  Jackson + Columbia: {Xtr.shape[0]} samples, "
          f"{int(ytr.sum())} case / {int((1-ytr).sum())} control, {nfeat} species")
    print("TEST   Raijmakers (entirely unseen): " +
          ", ".join(f"{k}={v.shape[0]}" for k, v in G.items()))

    rows = []
    for mn in ["logreg", "rf", "gbdt"]:
        P = {k: np.zeros(v.shape[0]) for k, v in G.items()}
        nrun = 0
        for s in args.seeds:
            m = {"logreg": make_pipeline(StandardScaler(),
                    LogisticRegression(C=0.1, max_iter=4000, random_state=s)),
                 "rf": RandomForestClassifier(n_estimators=500, random_state=s, n_jobs=-1),
                 "gbdt": GradientBoostingClassifier(random_state=s)}[mn]
            m.fit(Xtr.values, ytr.values)
            for k, v in G.items():
                P[k] += m.predict_proba(v.values)[:, 1]
            nrun += 1
            if mn == "logreg":
                break
        for k in P:
            P[k] /= nrun

        print(f"\n--- {mn} ---")
        print(f"  mean ME/CFS score:  HV={P['HV'].mean():.3f}  "
              f"QFS={P['QFS'].mean():.3f}  CFS={P['CFS'].mean():.3f}")
        for lab, a, b in [("CFS vs HV ", P["CFS"], P["HV"]),
                          ("QFS vs HV ", P["QFS"], P["HV"]),
                          ("CFS vs QFS", P["CFS"], P["QFS"])]:
            auc, lo, hi = boot_auc(a, b, args.boot)
            u, pu = stats.mannwhitneyu(a, b)
            flag = ""
            if lab.startswith("CFS vs QFS"):
                flag = "   <-- near 0.5 means NOT ME/CFS-specific"
            print(f"  AUC {lab}: {auc:.3f} [{lo:.3f}, {hi:.3f}]  p={pu:.3g}{flag}")
            rows.append(dict(model=mn, comparison=lab.strip(), auc=auc, lo=lo, hi=hi, p=pu,
                             n_pos=len(a), n_neg=len(b)))

    R = pd.DataFrame(rows)
    R.to_csv("results/specificity_results.csv", index=False)
    print("\nwrote specificity_results.csv")

    key = R[R.comparison == "CFS vs QFS"]
    print("\n=== VERDICT: can the model tell ME/CFS from Q-fever fatigue? ===")
    for _, r in key.iterrows():
        verdict = ("NO - indistinguishable" if r.lo <= 0.5 <= r.hi
                   else ("yes, partially" if r.auc > 0.5 else "inverted"))
        print(f"  {r.model:7} AUC={r.auc:.3f} [{r.lo:.3f}, {r.hi:.3f}]  -> {verdict}")


if __name__ == "__main__":
    main()
