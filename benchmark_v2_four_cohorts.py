#!/usr/bin/env python3
"""
benchmark_v2_four_cohorts.py — the benchmark with a fourth ME/CFS cohort added.

Cohorts
-------
  Jackson      BioMapAI's own (MetaPhlAn4)
  Columbia     Cell Host & Microbe 2023 (MetaPhlAn4)
  Raijmakers   ME/CFS + healthy + Q-fever fatigue (MetaPhlAn4)
  NagySzakal   Nagy-Szakal 2017, via curatedMetagenomicData (MetaPhlAn3)

Because NagySzakal is MetaPhlAn3, everything runs on the 520 non-SGB species
shared by the MetaPhlAn4 cohorts -- which also checks whether the earlier
904-species results survive the reduced feature space.

Runs
----
  1. Leave-one-cohort-out across all four cohorts, bootstrap 95% CIs.
  2. The same on the three original cohorts, so the feature-space change can be
     separated from the effect of adding a cohort.
  3. Repeat-sample check: does any cohort besides Jackson have multiple samples
     per participant (i.e. is the leakage issue present there too)?

Usage:  python benchmark_v2_four_cohorts.py [--boot 1000]
"""
import argparse, os, re, sqlite3, urllib.request
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import pyreadr

from cross_cohort_benchmark import fetch, clr, boot_ci
from chronic_illness_test import cmd_index, species_table


def load_all():
    p = fetch()
    rd = lambda k, **kw: pd.read_csv(p[k], low_memory=False, **kw)
    j, jm = rd("jackson_species", index_col=0), rd("jackson_meta", index_col=0)
    c_, cm = rd("columbia_species", index_col=0), rd("columbia_meta", index_col=0)
    r_ = rd("raij_species", index_col=0)

    shared = sorted(set(j.index.astype(str)) & set(c_.index.astype(str)) & set(r_.index.astype(str)))
    named = [s for s in shared if not re.search(r"SGB\d+", s)]
    prep = lambda df: df.apply(pd.to_numeric, errors="coerce").reindex(named).T.fillna(0.0)

    Xj = prep(j); yj = jm["study_ptorhc"].map({"MECFS": 1, "Control": 0})
    i = Xj.index.intersection(yj.dropna().index)
    Xj, yj, gj = Xj.loc[i], yj.loc[i].astype(int), jm["sample_id_tp1"].loc[i]

    Xc = prep(c_); yc = cm["sampletype"].map({"Case": 1, "Control": 0})
    i = Xc.index.intersection(yc.dropna().index)
    Xc, yc = Xc.loc[i], yc.loc[i].astype(int)
    gc = pd.Series(Xc.index, index=Xc.index)

    Xr = prep(r_)
    pre = pd.Series([re.sub(r"\d+$", "", s) for s in Xr.index], index=Xr.index)
    m = pre.isin(["CFS", "HV"]); Xr, yr = Xr[m], (pre[m] == "CFS").astype(int)
    gr = pd.Series(Xr.index, index=Xr.index)

    # --- fourth cohort from curatedMetagenomicData
    idx = cmd_index()
    url = idx.loc[idx.study == "NagySzakalD_2017", "url"].iloc[0]
    dest = "cmd_data/NagySzakalD_2017.rda"
    os.makedirs("cmd_data", exist_ok=True)
    if not os.path.exists(dest):
        urllib.request.urlretrieve(url, dest)
    S = species_table(dest).reindex(columns=named).fillna(0.0)
    A = pd.read_csv("cmd_curation_samples.csv", low_memory=False)
    A = A[A["__study"] == "NagySzakalD_2017"]
    idcol = "sample_id" if "sample_id" in A.columns else A.columns[0]
    lab = A.set_index(idcol)["disease"].astype(str)
    lab = lab[lab.isin(["Chronic Fatigue Syndrome", "Healthy"])]
    keep = [s for s in S.index if s in lab.index]
    Xn = S.loc[keep]
    yn = (lab.loc[keep] == "Chronic Fatigue Syndrome").astype(int)
    gn = pd.Series(Xn.index, index=Xn.index)

    coh = {"Jackson": (clr(Xj), yj, gj), "Columbia": (clr(Xc), yc, gc),
           "Raijmakers": (clr(Xr), yr, gr), "NagySzakal": (clr(Xn), yn, gn)}
    return coh, named


def models(seed=0):
    return {"logreg": make_pipeline(StandardScaler(),
                LogisticRegression(C=0.1, max_iter=4000, random_state=seed)),
            "rf": RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
            "gbdt": GradientBoostingClassifier(random_state=seed)}


def loco(coh, boot, seeds, tag, rows):
    print(f"\n=== LEAVE-ONE-COHORT-OUT: {tag} ({len(coh)} cohorts) ===")
    for test in coh:
        tr = [k for k in coh if k != test]
        Xtr = pd.concat([coh[k][0] for k in tr]); ytr = pd.concat([coh[k][1] for k in tr])
        Xte, yte = coh[test][0], coh[test][1]
        for mn in ["logreg", "rf", "gbdt"]:
            aucs, pm = [], np.zeros(len(yte))
            for s in seeds:
                m = models(s)[mn]; m.fit(Xtr.values, ytr.values)
                p = m.predict_proba(Xte.values)[:, 1]
                aucs.append(roc_auc_score(yte, p)); pm += p
                if mn == "logreg":
                    break
            pm /= len(aucs)
            lo, hi = boot_ci(yte, pm, boot)
            rows.append(dict(setting=tag, test_cohort=test, model=mn,
                             auc=float(np.mean(aucs)), lo=lo, hi=hi,
                             n_test=len(yte), n_train=len(ytr)))
            print(f"  test={test:11} {mn:7} AUC={np.mean(aucs):.3f} [{lo:.3f},{hi:.3f}]"
                  f"  (train {len(ytr)}, test {len(yte)})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    coh, named = load_all()
    print(f"feature space: {len(named)} non-SGB species\n")
    for k, (X, y, g) in coh.items():
        reps = (g.value_counts() > 1).sum()
        print(f"  {k:11} {X.shape[0]:>4} samples  {g.nunique():>4} participants  "
              f"{int(y.sum()):>3} case / {int((1-y).sum()):>3} control  "
              f"| participants with >1 sample: {reps}")

    rows = []
    loco(coh, a.boot, [0, 1, 2], "4 cohorts", rows)
    loco({k: v for k, v in coh.items() if k != "NagySzakal"}, a.boot, [0, 1, 2],
         "3 cohorts (520 species)", rows)

    R = pd.DataFrame(rows)
    R.to_csv("results/benchmark_v2_results.csv", index=False)
    print("\n=== mean AUC by model and setting ===")
    print(R.pivot_table(index="model", columns="setting", values="auc").round(3).to_string())
    print("\nreference, 3 cohorts on the full 904-species space: logreg 0.643, rf 0.735, gbdt 0.669")
    print("wrote benchmark_v2_results.csv")


if __name__ == "__main__":
    main()
