#!/usr/bin/env python3
"""
long_covid_tests.py: first pass over public long COVID blood datasets.

Asks three things of each dataset:
  1. How well do two standard models separate long COVID from comparison groups when each person
     stays on one side of the split?
  2. Where people gave several samples, how much higher is the score when samples are split freely?
  3. Can a nuisance variable (sequencing depth, library quality, age, sex) do the job by itself?

  GSE226260  two cohorts, repeat samples   long COVID vs recovered
  GSE295721  repeat samples in cases only  long COVID vs recovered, and vs healthy
  GSE270045  one sample each               long COVID with fatigue vs healthy
  GSE251849  one sample each               long COVID vs healthy and recovered
  GSE275334  one sample each, gene panel   long COVID, ME/CFS and healthy people side by side

These are tests of datasets, not reruns of any paper's published classifier. Intervals resample whole
people. p-values shuffle labels between people. Labels are in inputs/long_covid_labels.csv, taken from
the GEO records. Four GSE295721 samples whose names differ between GEO and the count file are left out.

    python long_covid_tests.py --jobs 4
"""
import argparse, os, re
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from mecfs_common import GEO, cluster_ci, fetch, mean_auc, oof, perm_p, permute_groups

FILES = {"GSE226260_cohort1": "GSE226nnn/GSE226260/suppl/GSE226260_combined.ExprData.updated.csv.gz",
         "GSE226260_cohort2": "GSE226nnn/GSE226260/suppl/GSE226260_AdditionalSamples.rawCounts.csv.gz",
         "GSE295721": "GSE295nnn/GSE295721/suppl/GSE295721_counts_per_sample_300samples.csv.gz",
         "GSE270045": "GSE270nnn/GSE270045/suppl/GSE270045_LC_counts.tsv.gz",
         "GSE251849": "GSE251nnn/GSE251849/suppl/GSE251849_Counts.txt.gz",
         "GSE275334": "GSE275nnn/GSE275334/suppl/GSE275334_File_1_Normalised.xlsx"}


def counts(name, d):
    p = fetch(GEO + FILES[name], d)
    C = pd.read_csv(p, sep="," if ".csv" in p else "\t", low_memory=False)
    if name == "GSE295721":
        C = C.dropna(subset=["SYMBOL"]).drop_duplicates("SYMBOL").set_index("SYMBOL").filter(regex=r"\.BAM$")
        C.columns = [re.sub(r"^X", "LC", c[:-4]).replace(".", "-") for c in C.columns]
    else: C = C.drop_duplicates(C.columns[0]).set_index(C.columns[0])
    return C.apply(pd.to_numeric, errors="coerce").fillna(0)


def quality(C):
    """Per-sample facts that carry no biology of interest."""
    return pd.DataFrame(dict(depth=np.log(C.sum()), genes_detected=(C > 0).sum(), share_in_top_50=C.apply(lambda s: s.nlargest(50).sum() / s.sum())))


def prepare(C):
    """log2 counts per million for genes above 1 CPM in at least a fifth of samples. Uses no labels."""
    cpm = C / C.sum() * 1e6; C = C[(cpm > 1).mean(axis=1) >= .2]
    return np.log2((C + .5) / (C.sum() + 1) * 1e6).T.values


def either_way(y, x): a = roc_auc_score(y, x); return max(a, 1 - a)


def evaluate(name, X, y, g, nuisance, perms, jobs, rows, out, oofs):
    u = pd.DataFrame(dict(g=g, y=y)).drop_duplicates("g"); k = min(5, int(u.y.value_counts().min()))
    r = dict(comparison=name, samples=len(y), people=len(u), cases=int(u.y.sum()), controls=int((u.y == 0).sum()), features=X.shape[1], folds=k)
    r.update({f"{n}_alone": either_way(y, v) for n, v in nuisance.items() if pd.notna(v).all()})
    for m in ("logreg", "rf"):
        if len(u) < len(y): r[f"{m}_by_sample"] = mean_auc(y, oof(m, X, y, None, k=k, n_jobs=jobs))
        P = oof(m, X, y, g, k=k, n_jobs=jobs); r[f"{m}_by_person"] = mean_auc(y, P); r[f"{m}_lo"], r[f"{m}_hi"] = cluster_ci(y, P, g)
        oofs.append(pd.DataFrame(dict(comparison=name, model=m, row=np.arange(len(y)), y=y, score=P.mean(0))))
    f = lambda b: (lambda yp: mean_auc(yp, oof("logreg", X, yp, g, k=k, n_jobs=1)))(permute_groups(y, g, np.random.default_rng(10_000 + b)))
    N = np.array(Parallel(n_jobs=jobs)(delayed(f)(b) for b in range(perms))); r.update(p=perm_p(r["logreg_by_person"], N), null_mean=N.mean(), null_sd=N.std())
    rows.append(r); pd.DataFrame(rows).round(5).to_csv(out, index=False); print({a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="geo_data"); ap.add_argument("--perms", type=int, default=500); ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out", default="results/long_covid_first_pass.csv"); a = ap.parse_args(); rows, oofs = [], []
    L = pd.read_csv("inputs/long_covid_labels.csv", dtype=str); go = lambda *z: evaluate(*z, a.perms, a.jobs, rows, a.out, oofs)

    def run(ds, title, keep):
        C = cache[ds]; l = L[(L.dataset == ds) & L["sample"].isin(C.columns)]; l = l[keep(l)]; y = (l.group == "long COVID").astype(int).values
        q = {n: v.values for n, v in quality(C[l["sample"]]).items()}
        age = pd.to_numeric(l.age, errors="coerce"); q["age"] = age.fillna(age.median()).values; q["sex"] = (l.sex == "F").astype(float).where(l.sex.notna()).values
        if ds == "GSE226260_cohort1": q["draw_date"] = pd.to_datetime(l.visit).astype("int64").values.astype(float)
        go(title, prepare(C[l["sample"]]), y, l.person.values, q)

    cache = {n: counts(n, a.data_dir) for n in list(FILES)[:4]}
    first = lambda l: ~l.visit.isin(["PASC Follow-up"]) & ~l["sample"].str.contains("-2$")
    run("GSE226260_cohort1", "GSE226260 cohort 1: long COVID vs recovered", lambda l: l.group.notna())
    run("GSE226260_cohort2", "GSE226260 cohort 2: long COVID vs recovered", lambda l: l.group.notna())
    run("GSE270045", "GSE270045: long COVID with fatigue vs healthy", lambda l: l.group.notna())
    C = counts("GSE251849", a.data_dir); y = np.array([int(c.startswith("Long")) for c in C.columns])
    go("GSE251849: long COVID vs healthy and recovered", prepare(C), y, np.array(C.columns), {n: v.values for n, v in quality(C).items()})
    N = pd.read_excel(fetch(GEO + FILES["GSE275334"], a.data_dir), sheet_name="Normalised counts").set_index("Symbol")
    N = N[[c for c in N.columns if re.match(r"(HC|LC|ME)", str(c))]].apply(pd.to_numeric, errors="coerce").dropna(); gp = np.array([c[:2] for c in N.columns])
    full = dict(LC="long COVID", ME="ME/CFS", HC="healthy")
    for p, q in (("LC", "HC"), ("ME", "HC"), ("ME", "LC")):
        k = np.isin(gp, [p, q]); go(f"GSE275334: {full[p]} vs {full[q]}", N.values.T[k], (gp[k] == p).astype(int), np.array(N.columns)[k], {})
    run("GSE295721", "GSE295721: long COVID vs recovered, first visit", lambda l: first(l) & (l.group != "healthy"))
    run("GSE295721", "GSE295721: long COVID vs healthy, first visit", lambda l: first(l) & (l.group != "recovered"))
    run("GSE295721", "GSE295721: long COVID vs healthy and recovered, all visits", lambda l: l.group.notna())
    pd.concat(oofs).round(5).to_csv(a.out.replace(".csv", "_scores.csv"), index=False); print("LONG COVID DONE", flush=True)


if __name__ == "__main__":
    main()
