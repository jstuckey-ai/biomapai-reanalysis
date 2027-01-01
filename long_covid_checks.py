#!/usr/bin/env python3
"""
long_covid_checks.py: should the high scores in long_covid_tests.py be believed?

  controls   Comparisons that ought to score low if the model reads illness: two groups who BOTH have
             long COVID, the same illness at two visits, and two groups WITHOUT long COVID.
             Also repeats each comparison with 50 random genes. A high score from genes picked at
             random points to a broad shift across the whole sample, as a processing batch would cause.
  panel      GSE275334 gene panel, the one dataset with ME/CFS, long COVID and healthy people together.
             Were the groups spread over assay cartridges? Do quality measures, age or sex separate
             them alone? Does a model trained on one illness recognise the other?
  transfer   Train on one dataset and test on another. A batch effect belongs to one dataset, so it
             should not carry over; a shared illness signal should.

Each dataset is standardised gene by gene on its own samples before transfer, without using labels.

    python long_covid_checks.py --jobs 4
"""
import argparse, gzip, re, tarfile
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from mecfs_common import GEO, cluster_ci, fetch, lr_scores, mean_auc, oof
from long_covid_tests import FILES, counts, either_way, prepare, quality

GENE_INFO = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz"


def symbols(d):
    """Ensembl gene ID to symbol, from NCBI Gene."""
    A = pd.read_csv(fetch(GENE_INFO, d), sep="\t", low_memory=False); A["ens"] = A.dbXrefs.str.extract(r"Ensembl:(ENSG\d+)")[0]
    return A.dropna(subset=["ens"]).drop_duplicates("ens").set_index("ens").Symbol


def by_symbol(C, m):
    C = C.copy(); i = pd.Index(C.index.astype(str))
    if i.str.startswith("ENSG").mean() > .5: i = pd.Index(i.str.replace(r"\.\d+$", "", regex=True).map(m))
    C.index = i; C = C[C.index.notna()]; return C[~C.index.duplicated()]


def logcpm(C):
    cpm = C / C.sum() * 1e6; C = C[(cpm > 1).mean(axis=1) >= .2]; return np.log2((C + .5) / (C.sum() + 1) * 1e6)


def control(name, kind, C, y, g, jobs, rows):
    X = prepare(C); k = min(5, int(pd.DataFrame(dict(g=g, y=y)).drop_duplicates("g").y.value_counts().min())); r = np.random.default_rng(0)
    P = oof("logreg", X, y, g, k=k, n_jobs=jobs); lo, hi = cluster_ci(y, P, g, 1000)
    few = [mean_auc(y, oof("logreg", X[:, r.choice(X.shape[1], 50, replace=False)], y, g, k=k)) for _ in range(20)]
    q = quality(C); rows.append(dict(check=kind, comparison=name, samples=len(y), people=len(set(g)), n_first=int(y.sum()), n_second=int((1 - y).sum()), auc=mean_auc(y, P), lo=lo, hi=hi,
                                     auc_50_random_genes=np.mean(few), best_quality_measure_alone=max(either_way(y, q[c]) for c in q)))
    print({a: round(b, 3) if isinstance(b, float) else b for a, b in rows[-1].items()}, flush=True)


def panel(d, l):
    """Results go to results/long_covid_panel.csv."""
    R = []
    with tarfile.open(fetch(GEO + "GSE275nnn/GSE275334/suppl/GSE275334_RAW.tar", d)) as h:
        for m in h.getmembers():
            if m.isfile() and m.name.endswith(".RCC.gz"):
                x = gzip.decompress(h.extractfile(m).read()).decode("latin-1"); R.append((re.search(r"_([A-Z]{2}\d+)", m.name)[1], re.search(r"^CartridgeID,([^\r\n]*)", x, re.M)[1]))
    R = pd.Series(dict(R)); print("\nGSE275334 samples per cartridge"); print(pd.crosstab(R, R.index.str[:2]).to_string())
    book = fetch(GEO + FILES["GSE275334"], d); S = pd.read_excel(book, sheet_name="Sample QC").set_index("Sample name").select_dtypes("number").drop(columns="Sample ID", errors="ignore"); S = S.loc[:, S.nunique() > 2]
    N = pd.read_excel(book, sheet_name="Normalised counts").set_index("Symbol"); N = N[[c for c in N.columns if re.match(r"(HC|LC|ME)", str(c))]].apply(pd.to_numeric, errors="coerce").dropna()
    X, ids = N.values.T, np.array(N.columns); gp = np.array([c[:2] for c in ids]); S = S.loc[ids]; S["age"] = pd.to_numeric(l.age.reindex(ids)).values; S["sex"] = (l.sex.reindex(ids) == "F").astype(float).values; out = []
    from sklearn.model_selection import KFold
    for p, q in (("LC", "HC"), ("ME", "HC"), ("ME", "LC")):
        k = np.isin(gp, [p, q]); y = (gp[k] == p).astype(int); P = oof("logreg", X[k], y, ids[k]); lo, hi = cluster_ci(y, P, ids[k], 1000); alone = {c: either_way(y, S[c].values[k]) for c in S}; best = max(alone, key=alone.get)
        out.append(dict(test=f"{p} vs {q}, cross-validated", auc=mean_auc(y, P), lo=lo, hi=hi, age_alone=alone["age"], sex_alone=alone["sex"], strongest_nuisance=best, nuisance_auc=alone[best]))
    hc = np.where(gp == "HC")[0]
    for tr, te in (("ME", "LC"), ("LC", "ME")):                  # healthy people are never in both training and test
        a, b = np.where(gp == tr)[0], np.where(gp == te)[0]; P = np.zeros((20, len(hc) + len(b)))
        for s in range(20):
            for f, (i, j) in enumerate(KFold(5, shuffle=True, random_state=s).split(hc)):
                u = np.r_[a, hc[i]]; z = lr_scores(X[u], (gp[u] == tr).astype(int), X[np.r_[hc[j], b]]); P[s, j] = z[:len(j)]; P[s, len(hc):] += z[len(j):] / 5
        y = np.r_[np.zeros(len(hc)), np.ones(len(b))].astype(int); lo, hi = cluster_ci(y, P, np.r_[ids[hc], ids[b]], 1000); out.append(dict(test=f"trained on {tr} vs HC, tested on {te} vs unseen HC", auc=mean_auc(y, P), lo=lo, hi=hi))
    R = pd.DataFrame(out); R.round(5).to_csv("results/long_covid_panel.csv", index=False); print(R.round(3).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="geo_data"); ap.add_argument("--jobs", type=int, default=-1); a = ap.parse_args(); d, rows = a.data_dir, []
    L = pd.read_csv("inputs/long_covid_labels.csv", dtype=str); C = {n: counts(n, d) for n in list(FILES)[:5]}
    lab = lambda ds: L[(L.dataset == ds) & L["sample"].isin(C[ds].columns)]

    # ------------------------------------------------------------ controls
    l = lab("GSE295721"); v = l.visit
    for name, kind, A, B in (("long COVID vs healthy", "of interest", ["PASC"], ["Healthy"]), ("long COVID vs recovered", "of interest", ["PASC"], ["Post-COVID no PASC"]),
                             ("long COVID main group vs long COVID trajectory group", "negative control", ["PASC"], ["PASC Trajectory"]),
                             ("long COVID first visit vs follow-up visit", "negative control", ["PASC"], ["PASC Follow-up"]),
                             ("healthy vs recovered, no long COVID in either", "negative control", ["Healthy"], ["Post-COVID no PASC"])):
        q = l[v.isin(A + B)]; control("GSE295721: " + name, kind, C["GSE295721"][q["sample"]], q.visit.isin(A).astype(int).values, q.person.values, a.jobs, rows)
    for ds, n in (("GSE226260_cohort1", "long COVID vs recovered"), ("GSE226260_cohort2", "long COVID vs recovered"), ("GSE270045", "long COVID with fatigue vs healthy")):
        q = lab(ds); control(f"{ds.replace('_', ' ')}: {n}", "of interest", C[ds][q["sample"]], (q.group == "long COVID").astype(int).values, q.person.values, a.jobs, rows)
    q = lab("GSE226260_cohort2"); e, t = q.visit.eq("3_6M"), q.visit.eq(">12M"); q = q[(e | t)]
    control("GSE226260 cohort2: 3-6 months vs over 12 months", "negative control", C["GSE226260_cohort2"][q["sample"]], q.visit.eq("3_6M").astype(int).values, q.person.values, a.jobs, rows)
    pd.DataFrame(rows).round(5).to_csv("results/long_covid_controls.csv", index=False)
    q = lab("GSE270045"); M = logcpm(C["GSE270045"][q["sample"]]); y = (q.group == "long COVID").astype(int).values; A = np.array([roc_auc_score(y, x) for x in M.values])
    print(f"GSE270045: {((A == 1) | (A == 0)).sum()} of {len(A)} genes separate the groups perfectly on their own; {((A > .95) | (A < .05)).sum()} nearly do"); print("  strongest:", list(M.index[np.argsort(-np.abs(A - .5))[:25]]), flush=True)

    # ------------------------------------------------------------ panel quality
    panel(d, L[L.dataset == "GSE275334"].set_index("sample"))

    # ------------------------------------------------------------ transfer
    m = symbols(d); T = {}
    for n, ds, title in (("GSE226260_cohort1", "GSE226260_cohort1", "GSE226260 cohort 1, PBMC"), ("GSE226260_cohort2", "GSE226260_cohort2", "GSE226260 cohort 2, blood"),
                         ("GSE295721", "GSE295721", "GSE295721, blood"), ("GSE270045", "GSE270045", "GSE270045, blood")):
        q = lab(ds); q = q[~q["sample"].str.contains(r"-2$")] if ds == "GSE295721" else q
        T[title] = (by_symbol(C[ds][q["sample"]], m), (q.group == "long COVID").astype(int).values, q.person.values)
    K = C["GSE251849"]; T["GSE251849, PBMC"] = (by_symbol(K, m), np.array([int(c.startswith("Long")) for c in K.columns]), np.array(K.columns))
    E = {n: logcpm(t[0]) for n, t in T.items()}; common = sorted(set.intersection(*[set(x.index.astype(str)) for x in E.values()])); print(f"\n{len(common)} genes expressed in all five datasets")
    Z = {n: (lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6))(x.loc[common].T.values) for n, x in E.items()}; out = []
    for te in T:
        y, g = T[te][1:]; k = min(5, int(pd.DataFrame(dict(g=g, y=y)).drop_duplicates("g").y.value_counts().min())); P = oof("logreg", Z[te], y, g, k=k); lo, hi = cluster_ci(y, P, g, 1000)
        out.append(dict(trained_on="same dataset, cross-validated", tested_on=te, auc=mean_auc(y, P), lo=lo, hi=hi)); rest = [x for x in T if x != te]
        for tr in [[x] for x in rest] + [rest]:
            p = lr_scores(np.vstack([Z[x] for x in tr]), np.concatenate([T[x][1] for x in tr]), Z[te]); lo, hi = cluster_ci(y, p[None], g, 1000)
            out.append(dict(trained_on=tr[0] if len(tr) == 1 else "the other four pooled", tested_on=te, auc=roc_auc_score(y, p), lo=lo, hi=hi))
    R = pd.DataFrame(out); R.round(5).to_csv("results/long_covid_transfer.csv", index=False); print(R.pivot(index="trained_on", columns="tested_on", values="auc").round(2).to_string())
    o = R[~R.trained_on.isin(["same dataset, cross-validated", "the other four pooled"])].auc; print(f"single-dataset transfer: mean {o.mean():.3f}, range {o.min():.3f} to {o.max():.3f}\nCHECKS DONE")


if __name__ == "__main__":
    main()
