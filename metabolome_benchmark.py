#!/usr/bin/env python3
"""
metabolome_benchmark.py — a blood-based ME/CFS benchmark, built the same way as the gut one.

Cohorts (both Metabolon platform, so the metabolite panels overlap)
------------------------------------------------------------------
  Jackson   BioMapAI's own plasma metabolome (730 metabolites, 414 samples)
  Germain   jci.insight 2022, two-day exercise challenge
            (404 samples from 106 participants, 4 timepoints each: D1/D2 x PRE/POST)

A third cohort (Int.J.Mol.Sci. 2022) was examined and rejected: a different
analytical platform meant only 33 metabolites matched Jackson's by name, against
553 for Germain. Metabolomics has no equivalent of MetaPhlAn's fixed taxonomy, so
cross-platform pooling is generally not possible.

Runs
----
  1. Cross-cohort: train on one, test on the other. Both directions.
  2. Within-cohort, sample-level vs participant-level folds. BOTH cohorts have
     repeat samples per participant, so both are exposed to the leakage issue
     this project started from.
  3. Exercise effect: does the model behave differently on pre- vs post-exertion
     blood? Post-exertional malaise is the cardinal ME/CFS symptom, and this is
     the only public cohort with paired samples around exertion.

Usage:  python metabolome_benchmark.py [--boot 1000]
"""
import argparse, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

from cross_cohort_benchmark import boot_ci

norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())


def load():
    # --- Jackson
    j = pd.read_csv("metab_data/jackson_metabolome.csv", index_col=0, low_memory=False)
    jm = pd.read_csv("metab_data/jackson_metadata.csv", index_col=0, low_memory=False)
    j.index = [norm(x) for x in j.index]
    j = j[~j.index.duplicated()].T                       # samples x metabolites
    yj = jm["study_ptorhc"].map({"MECFS": 1, "Control": 0})
    gj = jm["sample_id_tp1"]
    i = j.index.intersection(yj.dropna().index)
    Xj, yj, gj = j.loc[i], yj.loc[i].astype(int), gj.loc[i]

    # --- Germain (jci.insight 2022)
    hdr = pd.read_excel("metab_data/jci_insight_2022.xlsx", sheet_name="Original Dataset",
                        header=None, nrows=7)
    d = pd.read_excel("metab_data/jci_insight_2022.xlsx", sheet_name="Original Dataset", header=7)
    bio = [norm(x) for x in d["BIOCHEMICAL"]]
    scol = list(d.columns[16:])                          # sample columns (15 is the "ID" label)
    G = d[scol].T
    G.columns = bio
    G = G.loc[:, ~G.columns.duplicated()]
    meta = pd.DataFrame({
        "subject":  hdr.iloc[0, 16:16 + len(scol)].values,
        "phenotype": hdr.iloc[1, 16:16 + len(scol)].values,
        "timepoint": hdr.iloc[2, 16:16 + len(scol)].values,
    }, index=G.index)
    meta = meta.dropna(subset=["phenotype"])
    G = G.loc[meta.index]
    yg = (meta.phenotype == "CFS").astype(int)
    gg = meta.subject
    tp = meta.timepoint

    shared = sorted(set(Xj.columns) & set(G.columns))
    Xj = Xj[shared].apply(pd.to_numeric, errors="coerce")
    G = G[shared].apply(pd.to_numeric, errors="coerce")
    return Xj, yj, gj, G, yg, gg, tp, shared


def prep(X):
    """log-transform, median-impute, z-score. Metabolomics is not compositional."""
    X = X.copy()
    X = X.fillna(X.median())
    X = np.log1p(X.clip(lower=0))
    return (X - X.mean()) / X.std().replace(0, 1)


def models(seed=0):
    return {"logreg": make_pipeline(StandardScaler(),
                LogisticRegression(C=0.1, max_iter=4000, random_state=seed)),
            "rf": RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
            "catboost": CatBoostClassifier(iterations=400, learning_rate=0.03, depth=4,
                l2_leaf_reg=10.0, rsm=0.3, random_seed=seed, verbose=0,
                allow_writing_files=False)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    Xj, yj, gj, Xg, yg, gg, tp, shared = load()
    print(f"shared metabolites: {len(shared)}")
    print(f"  Jackson {Xj.shape[0]:>4} samples  {gj.nunique():>4} participants  "
          f"{int(yj.sum())} case / {int((1-yj).sum())} control")
    print(f"  Germain {Xg.shape[0]:>4} samples  {gg.nunique():>4} participants  "
          f"{int(yg.sum())} case / {int((1-yg).sum())} control")
    print(f"  Germain timepoints: {tp.value_counts().to_dict()}")

    Zj, Zg = prep(Xj), prep(Xg)
    rows = []

    print("\n=== 1. CROSS-COHORT ===")
    for tag, Xtr, ytr, Xte, yte in [("Jackson -> Germain", Zj, yj, Zg, yg),
                                    ("Germain -> Jackson", Zg, yg, Zj, yj)]:
        for mn in models():
            aucs, pm = [], np.zeros(len(yte))
            for s in ([0] if mn == "logreg" else [0, 1, 2]):
                m = models(s)[mn]; m.fit(Xtr.values, ytr.values)
                p = m.predict_proba(Xte.values)[:, 1]
                aucs.append(roc_auc_score(yte, p)); pm += p
            pm /= len(aucs); lo, hi = boot_ci(yte, pm, a.boot)
            rows.append(dict(eval="cross_cohort", setting=tag, model=mn,
                             auc=float(np.mean(aucs)), lo=lo, hi=hi))
            print(f"  {tag:20} {mn:9} AUC={np.mean(aucs):.3f} [{lo:.3f},{hi:.3f}]")

    print("\n=== 2. WITHIN-COHORT: sample vs participant splits ===")
    for name, Z, y, g in [("Jackson", Zj, yj, gj), ("Germain", Zg, yg, gg)]:
        for mn in models():
            m = models(0)[mn]
            ps = cross_val_predict(m, Z.values, y.values, method="predict_proba",
                  cv=StratifiedKFold(5, shuffle=True, random_state=0))[:, 1]
            pp = cross_val_predict(m, Z.values, y.values, groups=g.values,
                  method="predict_proba",
                  cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))[:, 1]
            a_s, a_p = roc_auc_score(y, ps), roc_auc_score(y, pp)
            lo, hi = boot_ci(y, pp, a.boot)
            rows.append(dict(eval="within", setting=name, model=mn, auc=a_p, lo=lo, hi=hi,
                             auc_sample_split=a_s, leakage_gap=a_s - a_p))
            print(f"  {name:8} {mn:9} sample={a_s:.3f}  participant={a_p:.3f} "
                  f"[{lo:.3f},{hi:.3f}]  gap={a_s-a_p:+.3f}")

    print("\n=== 3. EXERCISE EFFECT (Germain, participant-split predictions) ===")
    m = models(0)["catboost"]
    pp = cross_val_predict(m, Zg.values, yg.values, groups=gg.values, method="predict_proba",
          cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))[:, 1]
    S = pd.DataFrame({"p": pp, "y": yg.values, "tp": tp.values})
    for t in ["D1-PRE", "D1-POST", "D2-PRE", "D2-POST"]:
        s = S[S.tp == t]
        if len(s) < 20: continue
        auc = roc_auc_score(s.y, s.p)
        rows.append(dict(eval="timepoint", setting=t, model="catboost", auc=auc,
                         lo=np.nan, hi=np.nan, n=len(s)))
        print(f"  {t:9} AUC={auc:.3f}  (n={len(s)}, {int(s.y.sum())} CFS)")
    pre = S[S.tp.isin(["D1-PRE", "D2-PRE"])]; post = S[S.tp.isin(["D1-POST", "D2-POST"])]
    print(f"  pooled PRE  AUC={roc_auc_score(pre.y,pre.p):.3f} (n={len(pre)})")
    print(f"  pooled POST AUC={roc_auc_score(post.y,post.p):.3f} (n={len(post)})")

    pd.DataFrame(rows).to_csv("results/metabolome_results.csv", index=False)
    print("\nwrote metabolome_results.csv")
    print("reference, gut benchmark: CatBoost mean AUC 0.746 across four cohorts")


if __name__ == "__main__":
    main()
