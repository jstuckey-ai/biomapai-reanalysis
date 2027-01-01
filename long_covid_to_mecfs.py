#!/usr/bin/env python3
"""
long_covid_to_mecfs.py: does a model trained on long COVID recognise ME/CFS?

Trains on five long COVID blood RNA datasets, one at a time and pooled, and tests on ME/CFS datasets
that played no part in training. Also runs the reverse. Each dataset is standardised gene by gene on
its own samples first, without labels, because the measurements are on different scales. The same
models are also pointed at a fibromyalgia dataset, to see whether any signal is particular to ME/CFS.

  ME/CFS   GSE128078 whole blood, 25 people · GSE293840 plasma cell-free RNA, 168 people
           GSE16059 white cells, 32 discordant twin pairs
  Other    GSE67311 fibromyalgia, whole blood, 129 people

GSE275334, where both illnesses were measured together, is tested in long_covid_checks.py.

    python long_covid_to_mecfs.py
"""
import argparse, gzip, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from mecfs_common import GEO, cluster_ci, fetch, lr_scores, mean_auc, oof, series_matrix
from long_covid_checks import by_symbol, logcpm, symbols
from long_covid_tests import counts

REFFLAT = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refFlat.txt.gz"
ANNOT = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL{}nnn/GPL{}/annot/GPL{}.annot.gz"


def probes(gpl, d):
    """Probe to gene symbol, from GEO's own platform annotation. Probes matching several genes are dropped."""
    p = fetch(ANNOT.format(gpl[:-3], gpl, gpl), d)
    with gzip.open(p, "rt", errors="replace") as h: skip = next(i for i, l in enumerate(h) if l.startswith("!platform_table_begin")) + 1
    A = pd.read_csv(p, sep="\t", skiprows=skip, low_memory=False, comment="!", dtype=str).dropna(subset=["Gene symbol"]); A = A[~A["Gene symbol"].str.contains("///")]; return A.set_index("ID")["Gene symbol"]


def collapse(E, m):
    """One row per gene: the member with the highest mean."""
    E = E.copy(); E.index = E.index.astype(str); E = E[E.index.isin(m.index)]; g = m.reindex(E.index).values; o = np.argsort(-E.mean(axis=1).values); E, g = E.iloc[o], g[o]; k = ~pd.Index(g).duplicated(); E = E[k]; E.index = g[k]; return E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data-dir", default="geo_data"); a = ap.parse_args(); d = a.data_dir; m = symbols(d)
    L = pd.read_csv("inputs/long_covid_labels.csv", dtype=str); LC, ME = {}, {}
    for ds in ("GSE226260_cohort1", "GSE226260_cohort2", "GSE295721", "GSE270045"):
        C = counts(ds, d); q = L[(L.dataset == ds) & L["sample"].isin(C.columns)]; q = q[~q["sample"].str.contains(r"-2$")] if ds == "GSE295721" else q
        LC[ds.replace("_", " ")] = (logcpm(by_symbol(C[q["sample"]], m)), (q.group == "long COVID").astype(int).values, q.person.values)
    K = counts("GSE251849", d); LC["GSE251849"] = (logcpm(by_symbol(K, m)), np.array([int(c.startswith("Long")) for c in K.columns]), np.array(K.columns))

    rf = pd.read_csv(fetch(REFFLAT, d), sep="\t", header=None, usecols=[0, 1]).drop_duplicates(1).set_index(1)[0]
    meta, _ = series_matrix(fetch(GEO + "GSE128nnn/GSE128078/matrix/GSE128078_series_matrix.txt.gz", d)); X = pd.read_csv(fetch(GEO + "GSE128nnn/GSE128078/suppl/GSE128078_FES_isoforms_FPKM.txt.gz", d), sep="\t", index_col=0)[meta.title.tolist()]
    X = X[X.index.isin(rf.index)]; X = X.groupby(rf.reindex(X.index).values).sum(); X = np.log2(X + 1); y, g = (meta["disease state"] == "ME/CFS").astype(int).values, meta["individual identifier"].values
    ME["GSE128078 ME/CFS, whole blood"] = (X[(X > 1).mean(axis=1) >= .2], y, g)
    day = meta["timepoint (day)"].astype(str).values; k = day == "1"; ME["GSE128078 ME/CFS, before exercise only"] = (X.loc[(X > 1).mean(axis=1) >= .2, k], y[k], g[k])
    C = pd.read_csv(fetch(GEO + "GSE293nnn/GSE293840/suppl/GSE293840_raw_counts_all.csv.gz", "cfrna_data"), index_col=0); M = pd.read_csv("inputs/gse293840_meta.csv"); n = M.title.str.extract(r"cfs_cfrna_0*(\d+)")[0]; M.index = "cfs_cfrna_" + n; M = M.reindex(C.columns)
    ME["GSE293840 ME/CFS, cell-free RNA"] = (logcpm(by_symbol(C, m)), (~M.phenotype.str.contains("control", case=False)).astype(int).values, np.array(C.columns))
    meta, E = series_matrix(fetch(GEO + "GSE16nnn/GSE16059/matrix/GSE16059_series_matrix.txt.gz", d)); dx, pair = meta["diagnonsis"], meta["twin pair"]; keep = pair.isin(set(pair[dx == "CFS"])); E = E[meta.index[keep]].astype(float); E = np.log2(E.clip(lower=0) + 1) if E.values.max() > 50 else E
    ME["GSE16059 ME/CFS, twins"] = (collapse(E, probes("570", d)), (dx[keep] == "CFS").astype(int).values, pair[keep].values)
    meta, E = series_matrix(fetch(GEO + "GSE67nnn/GSE67311/matrix/GSE67311_series_matrix.txt.gz", d)); gpl = [l for l in gzip.open(os.path.join(d, "GSE67311_series_matrix.txt.gz"), "rt") if l.startswith("!Sample_platform_id")][0].split('"')[1][3:]
    try: FM = {"GSE67311 fibromyalgia, whole blood": (collapse(E[meta.index].astype(float), probes(gpl, d)), (meta.diagnosis == "fibromyalgia").astype(int).values, meta.title.str.replace(r"_\d+$", "", regex=True).values)}
    except Exception as e: print("fibromyalgia left out:", type(e).__name__, str(e)[:100]); FM = {}
    for n_, s in {**LC, **ME, **FM}.items(): print(f"{n_}: {s[0].shape[1]} samples, {len(set(s[2]))} people or pairs, {s[1].sum()} cases, {s[0].shape[0]} genes")

    out = []
    def transfer(train, test, direction):
        for te, (Et, y, g) in test.items():
            for name, tr in [(t, [t]) for t in train] + [("all pooled", list(train))]:
                if te in tr: continue
                c = sorted(set(Et.index.astype(str)).intersection(*[set(train[t][0].index.astype(str)) for t in tr])); z = lambda s: (lambda A: (A - A.mean(0)) / (A.std(0) + 1e-6))(s[0].loc[c].T.values.astype(float))
                w = np.vstack([z(train[t]) for t in tr]); yy = np.concatenate([train[t][1] for t in tr]); p = lr_scores(w, yy, z(test[te]), balanced=True); lo, hi = cluster_ci(y, p[None], g, 1000)
                out.append(dict(direction=direction, trained_on=name, tested_on=te, genes=len(c), auc=roc_auc_score(y, p), lo=lo, hi=hi))
    transfer(LC, {**ME, **FM}, "long COVID to ME/CFS"); one = {k_: v for k_, v in ME.items() if "before exercise" not in k_}; transfer(one, LC, "ME/CFS to long COVID"); transfer({k_: v for k_, v in one.items()}, {k_: v for k_, v in ME.items() if "before exercise" not in k_}, "ME/CFS to ME/CFS")
    for te, (Et, y, g) in {**ME, **FM}.items(): P = oof("logreg", Et.T.values.astype(float), y, g); lo, hi = cluster_ci(y, P, g, 1000); out.append(dict(direction="own cross-validation, by person or pair", trained_on="itself", tested_on=te, genes=Et.shape[0], auc=mean_auc(y, P), lo=lo, hi=hi))
    R = pd.DataFrame(out); R.round(5).to_csv("results/long_covid_to_mecfs.csv", index=False)
    for n_, q in R.groupby("direction", sort=False): print("\n" + n_); print(q.pivot(index="trained_on", columns="tested_on", values="auc").round(2).to_string())
    print("\nintervals for pooled models"); print(R[R.trained_on == "all pooled"][["direction", "tested_on", "auc", "lo", "hi"]].round(2).to_string(index=False)); print("TRANSFER DONE")


if __name__ == "__main__":
    main()
