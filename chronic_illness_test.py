#!/usr/bin/env python3
"""
chronic_illness_test.py — does the ME/CFS classifier just detect "chronically ill"?

Trains on our three MetaPhlAn4 ME/CFS cohorts (Jackson + Columbia + Raijmakers),
then scores unrelated chronic-disease cohorts from curatedMetagenomicData:
multiple sclerosis, Parkinson's, IBD, rheumatoid arthritis -- each against that
study's OWN healthy controls, so batch and site effects are matched.

If the model separates those diseases from their controls nearly as well as it
separates ME/CFS, it is detecting illness in general, not ME/CFS.

Bridging MetaPhlAn versions
---------------------------
Our cohorts are MetaPhlAn4; cMD is MetaPhlAn3. MetaPhlAn4's SGB-only species
(names containing "SGB") do not exist in MetaPhlAn3. We therefore restrict to
species without an SGB identifier, which carry ~92% of total abundance.

Usage:  python chronic_illness_test.py
"""
import os, re, sqlite3, urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

import pyreadr
from cross_cohort_benchmark import fetch, clr

TARGETS = {
    "Multiple Sclerosis":           "Multiple sclerosis",
    "Parkinson disease":            "Parkinson's",
    "Parkinson Disease":            "Parkinson's",
    "Inflammatory Bowel Disease;Crohn Disease":          "Crohn's disease",
    "Inflammatory Bowel Disease;Ulcerative Colitis":     "Ulcerative colitis",
    "Rheumatoid Arthritis":         "Rheumatoid arthritis",
    "Chronic Fatigue Syndrome":     "ME/CFS (independent)",
}
MIN_CASE, MIN_CTRL = 15, 10


def cmd_index():
    if not os.path.exists("eh.sqlite3"):                 # same table, shipped with the repository
        return pd.read_csv("inputs/cmd_eh_ids.csv")
    c = sqlite3.connect("eh.sqlite3")
    q = """SELECT r.title, rdp.rdatapath, lp.location_prefix FROM resources r
           JOIN rdatapaths rdp ON rdp.resource_id=r.id
           LEFT JOIN location_prefixes lp ON lp.id=r.location_prefix_id
           WHERE rdp.rdatapath LIKE '%curatedMetagenomicData%relative_abundance%'"""
    R = pd.read_sql(q, c)
    R["study"] = R.title.str.extract(r"^\d{4}-\d{2}-\d{2}\.(.+)\.relative_abundance$")
    R["release"] = R.title.str.extract(r"^(\d{4}-\d{2}-\d{2})")
    R["url"] = R.location_prefix + R.rdatapath
    return R.sort_values(["study", "release"]).drop_duplicates("study", keep="last")


def species_table(path):
    """Keep species rows from a cMD lineage-indexed matrix; return samples x species."""
    d = pyreadr.read_r(path)
    M = d[list(d.keys())[0]]
    keep = [t for t in M.index if "|s__" in t and "|t__" not in t]
    S = M.loc[keep]
    S.index = [t.split("|s__")[-1] for t in S.index]
    S = S[~S.index.duplicated()]
    return S.T.apply(pd.to_numeric, errors="coerce").fillna(0.0)


def main():
    # ---- our MetaPhlAn4 cohorts, restricted to non-SGB (MetaPhlAn3-compatible) species
    p = fetch()
    rd = lambda k, **kw: pd.read_csv(p[k], low_memory=False, **kw)
    j, jm = rd("jackson_species", index_col=0), rd("jackson_meta", index_col=0)
    c_, cm = rd("columbia_species", index_col=0), rd("columbia_meta", index_col=0)
    r_ = rd("raij_species", index_col=0)
    shared = sorted(set(j.index.astype(str)) & set(c_.index.astype(str)) & set(r_.index.astype(str)))
    named = [s for s in shared if not re.search(r"SGB\d+", s)]
    print(f"our shared species {len(shared)}; non-SGB (MetaPhlAn3-compatible) {len(named)}")

    prep = lambda df: df.apply(pd.to_numeric, errors="coerce").reindex(named).T.fillna(0.0)
    Xj = prep(j); yj = jm["study_ptorhc"].map({"MECFS": 1, "Control": 0})
    i = Xj.index.intersection(yj.dropna().index); Xj, yj = Xj.loc[i], yj.loc[i].astype(int)
    Xc = prep(c_); yc = cm["sampletype"].map({"Case": 1, "Control": 0})
    i = Xc.index.intersection(yc.dropna().index); Xc, yc = Xc.loc[i], yc.loc[i].astype(int)
    Xr = prep(r_)
    pre = pd.Series([re.sub(r"\d+$", "", s) for s in Xr.index], index=Xr.index)
    m = pre.isin(["CFS", "HV"]); Xr, yr = Xr[m], (pre[m] == "CFS").astype(int)

    Xtr = pd.concat([Xj, Xc, Xr]); ytr = pd.concat([yj, yc, yr])
    print(f"training set: {Xtr.shape[0]} samples, {int(ytr.sum())} ME/CFS / {int((1-ytr).sum())} control")

    # ---- which cMD studies have a target disease plus its own controls
    A = pd.read_csv("inputs/cmd_sample_labels.csv")
    A["disease"] = A["disease"].astype(str)
    idx = cmd_index()
    jobs = []
    for dis, label in TARGETS.items():
        sub = A[A.disease == dis]
        for study, g in sub.groupby("__study"):
            ctrl = A[(A.__study == study) & (A.disease == "Healthy")]
            if len(g) >= MIN_CASE and len(ctrl) >= MIN_CTRL and (idx.study == study).any():
                jobs.append((label, study, set(g.get("sample_id", g.iloc[:, 0])),
                             set(ctrl.get("sample_id", ctrl.iloc[:, 0]))))
    print(f"\neligible study/disease pairs: {len(jobs)}")

    os.makedirs("cmd_data", exist_ok=True)
    models = {
        "rf": RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000)),
    }
    Xtr_c = clr(Xtr)
    for m_ in models.values():
        m_.fit(Xtr_c.values, ytr.values)

    rows = []
    for label, study, cases, ctrls in jobs:
        url = idx.loc[idx.study == study, "url"].iloc[0]
        dest = f"cmd_data/{study}.rda"
        if not os.path.exists(dest):
            try:
                urllib.request.urlretrieve(url, dest)
            except Exception as e:
                print(f"  {study}: download failed ({type(e).__name__})"); continue
        try:
            S = species_table(dest)
        except Exception as e:
            print(f"  {study}: parse failed ({type(e).__name__})"); continue
        S = S.reindex(columns=named).fillna(0.0)
        cov = (S.sum(axis=1) > 0).mean()
        have_c = [s for s in S.index if s in cases]
        have_h = [s for s in S.index if s in ctrls]
        if len(have_c) < MIN_CASE or len(have_h) < MIN_CTRL:
            print(f"  {study}: sample ids did not match ({len(have_c)} case / {len(have_h)} ctrl)"); continue
        Z = clr(S)
        for mn, m_ in models.items():
            pc = m_.predict_proba(Z.loc[have_c].values)[:, 1]
            ph = m_.predict_proba(Z.loc[have_h].values)[:, 1]
            auc = roc_auc_score(np.r_[np.ones(len(pc)), np.zeros(len(ph))], np.r_[pc, ph])
            u, pu = stats.mannwhitneyu(pc, ph)
            rows.append(dict(disease=label, study=study, model=mn, auc=auc, p=pu,
                             mean_case=pc.mean(), mean_ctrl=ph.mean(),
                             n_case=len(have_c), n_ctrl=len(have_h), species_coverage=cov))
            print(f"  {label:22} {study:22} {mn:7} AUC={auc:.3f} p={pu:.2g} "
                  f"(n={len(have_c)}/{len(have_h)})")

    if not rows:
        print("\nno comparisons completed"); return
    R = pd.DataFrame(rows)
    R.to_csv("results/chronic_illness_results.csv", index=False)
    print("\n=== ME/CFS-model AUC separating each disease from its own controls ===")
    print(R.pivot_table(index="disease", columns="model", values="auc").round(3).to_string())
    print("\nreference: ME/CFS vs healthy, unseen cohort = 0.765 (random forest)")
    print("wrote chronic_illness_results.csv")


if __name__ == "__main__":
    main()
