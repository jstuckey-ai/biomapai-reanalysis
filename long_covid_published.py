#!/usr/bin/env python3
"""
long_covid_published.py: two published long COVID classifiers, re-examined on the authors' own data.

  klein    Klein et al., Nature 2023 (immune profiling; 101 long COVID, 42 recovered, 42 healthy).
           Reported: k-nearest-neighbour AUC 0.94 on all features, cortisol alone 0.96.
           Asks whether the pattern of MISSING measurements separates the groups by itself, and what
           is left among people and features measured in full.
  oxford   Dunstan et al., EBioMedicine 2026 (serum and urine metabolites; 65 long COVID, 64
           recovered). Reported: serum 0.654, urine 0.673, everything 0.702, and 0.808 for a panel
           whose members were ranked using the whole cohort. Asks how much of the last figure is due
           to choosing the panel before cross-validation. The paper itself says the panel was
           selected and evaluated in one cohort and may do worse elsewhere.

Everything is rebuilt from the papers' methods, in Python, not run from their code.

    python long_covid_published.py --jobs 8
"""
import argparse, os, re, urllib.request, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from mecfs_common import cluster_ci, lr_scores, mean_auc, perm_p
warnings.filterwarnings("ignore")

SPRINGER = "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-023-06651-y/MediaObjects/41586_2023_6651_MOESM{}_ESM.xlsx"
OXFORD = "https://ora.ox.ac.uk/objects/uuid:99ad802c-c8d9-453d-83f4-1eb2c99c0466/files/sgx41mm38n"


def get(url, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not (os.path.exists(p) and os.path.getsize(p)): urllib.request.urlretrieve(url, p)
    return p


def fill(A, B):
    """Median imputation and scaling, learned on the training people only."""
    m = np.nanmedian(A, 0); m = np.where(np.isnan(m), 0, m); A, B = np.where(np.isnan(A), m, A), np.where(np.isnan(B), m, B)
    s = StandardScaler().fit(A); return s.transform(A), s.transform(B)


def predict(model, A, y, B, seed):
    A, B = fill(A, B)
    if model == "logreg": return lr_scores(A, y, B)
    if model == "knn": return KNeighborsClassifier(10).fit(A, y).predict_proba(B)[:, 1]
    return RandomForestClassifier(500, random_state=seed, n_jobs=1).fit(A, y).predict_proba(B)[:, 1]


def cv(model, X, y, seeds=(0, 1, 2), k=10):
    P = np.zeros((len(seeds), len(y)))
    for a, s in enumerate(seeds):
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=s).split(X, y): P[a, te] = predict(model, X[tr], y[tr], X[te], s)
    return P


def line(rows, study, test, y, P, **kw):
    P = np.atleast_2d(P); lo, hi = cluster_ci(y, P, np.arange(len(y)), 1000)
    rows.append(dict(study=study, test=test, cases=int(y.sum()), others=int((1 - y).sum()), auc=mean_auc(y, P), lo=lo, hi=hi, **kw)); print({a: round(b, 3) if isinstance(b, float) else b for a, b in rows[-1].items()}, flush=True)


def alone(y, x):
    """A single measure as the score, turned so that it scores above 0.5. Missing values take the median."""
    x = pd.to_numeric(pd.Series(x), errors="coerce"); x = x.fillna(x.median()).values.astype(float); return x if roc_auc_score(y, x) >= .5 else -x


def klein(d, jobs, perms, rows):
    D = pd.read_excel(get(SPRINGER.format(4), f"{d}/klein/table_s3_myLC.xlsx")); D = D[D.x0_Censor_Complete != 1].reset_index(drop=True)
    grp = D.x0_Censor_Cohort_ID.values; y = (grp == 3).astype(int); num = lambda c: pd.to_numeric(D[c], errors="coerce")
    F = [c for c in D.columns if c.startswith("x1_") and re.search(r"_ML\d*$", c)]                 # the authors' own tag for modelled features
    X = D[F].apply(pd.to_numeric, errors="coerce"); X = X.loc[:, (X.notna().mean() >= .5) & ((X - X.median()).abs().median() > 0)]; M = X.isna()      # the paper's two filters
    print(f"\nKlein: {X.shape}, long COVID {y.sum()}, recovered {(grp == 2).sum()}, healthy {(grp == 1).sum()}"); print("share missing by group (1 healthy, 2 recovered, 3 long COVID):", M.groupby(grp).mean().mean(axis=1).round(3).to_dict())
    S = {"cytokines and hormones": "Cytokines_", "flow cytometry": "Flow_Cyt", "viral antibodies": "SI_|REAP_Virus|ELISA|RBD", "autoantibodies": "REAP_Antigen|REAP_Tissue"}; seg = {n: [c for c in X if re.match("x1_(" + p + ")", c)] for n, p in S.items()}
    print("people with no values at all, by segment:", {n: {int(g): int(X[c].isna().all(axis=1)[grp == g].sum()) for g in (1, 2, 3)} for n, c in seg.items()})
    L = lambda t, yy, P, **k: line(rows, "Klein 2023", t, yy, P, **k)
    for n, c in (("age", "x0_Demographics_Age"), ("sex", "x0_Demographics_Sex"), ("BMI", "x0_Demographics_BMI"), ("time of day of blood draw", "x0_Sample_Time_Min")): L(n + " alone", y, alone(y, D[c]))
    for m in ("knn", "logreg", "rf"): L("all features, missing values filled with medians", y, cv(m, X.values, y), model=m)
    L("NUMBER of missing values alone, no measurements used", y, alone(y, M.sum(axis=1)))
    L("WHICH values are missing, no measurements used", y, cv("logreg", M.values.astype(float)[:, M.values.std(0) > 0], y), model="logreg")
    full = (M.mean(axis=1) < .05).values; Xf = X.loc[full]; Xf = Xf.loc[:, Xf.notna().all() | (Xf.isna().mean() < .1)]; yf = y[full]
    print("people with under 5% missing, by group:", pd.Series(grp[full]).value_counts().to_dict()); L("fully measured people: number of missing values alone", yf, alone(yf, Xf.isna().sum(axis=1)))
    for m in ("knn", "logreg", "rf"): L("fully measured people, all features", yf, cv(m, Xf.values, yf), model=m)
    for n, c in seg.items():
        k = X[c].isna().mean(axis=1).values < .05
        if min(np.bincount(y[k], minlength=2)) >= 10: L(f"fully measured for this segment: {n}", y[k], cv("logreg", X.loc[k, c].values, y[k]), model="logreg")
    cor = num("x1_Cytokines_Cortisol_Obs_Conc_ng/mL_GG21.1_ML").astype(float); k = cor.notna().values; t = num("x0_Sample_Time_Min").astype(float); L("cortisol alone", y[k], alone(y[k], cor[k]))
    u = k & t.notna().values; h = np.c_[np.ones(u.sum()), t[u] / 600, (t[u] / 600) ** 2]; v = cor[u].values; ctl = y[u] == 0      # the file holds cortisol already standardised
    L("cortisol alone, adjusted for time of day (trend fitted in controls)", y[u], alone(y[u], v - h @ np.linalg.lstsq(h[ctl], v[ctl], rcond=None)[0])); print("correlation of cortisol with time of day, controls:", np.corrcoef(v[ctl], t[u][ctl])[0, 1].round(2))
    for nm, q in (("recovered", 2), ("healthy", 1)): w = k & np.isin(grp, [3, q]); L(f"cortisol alone, long COVID vs {nm}", y[w], alone(y[w], cor[w]))
    w = k & (grp != 3); L("NEGATIVE CONTROL: cortisol, recovered vs healthy", (grp[w] == 2).astype(int), alone((grp[w] == 2).astype(int), cor[w]))
    c = [x for x in seg["cytokines and hormones"] if "Cortisol" not in x]; k2 = X[c].isna().mean(axis=1).values < .05; L("cytokines and hormones without cortisol", y[k2], cv("logreg", X.loc[k2, c].values, y[k2]), model="logreg")
    for n_, c_ in seg.items():
        w = (X[c_].isna().mean(axis=1).values < .05) & (grp != 3); yw = (grp[w] == 2).astype(int)
        if min(np.bincount(yw, minlength=2)) >= 10: L(f"NEGATIVE CONTROL: recovered vs healthy, {n_}", yw, cv("logreg", X.loc[w, c_].values, yw), model="logreg"); L(f"NEGATIVE CONTROL: recovered vs healthy, {n_}", yw, cv("rf", X.loc[w, c_].values, yw), model="rf")
    n = full & (grp != 3); yn = (grp[n] == 2).astype(int)
    if min(np.bincount(yn, minlength=2)) >= 8: L("NEGATIVE CONTROL: recovered vs healthy, fully measured", yn, cv("logreg", Xf.loc[n[full]].values, yn, k=min(10, int(np.bincount(yn).min()))), model="logreg")
    def one(b): r = np.random.default_rng(b); yp = r.permutation(yf); return mean_auc(yp, cv("logreg", Xf.values, yp))
    N = Parallel(n_jobs=jobs)(delayed(one)(b) for b in range(perms)); a = mean_auc(yf, cv("logreg", Xf.values, yf)); print(f"fully measured, logreg: shuffled-label p = {perm_p(a, N):.4f}, null sd {np.std(N):.3f}", flush=True)
    E = pd.read_excel(get(SPRINGER.format(5), f"{d}/klein/table_s4_extLC.xlsx"), sheet_name="original sample data"); print("external cohort groups:", E.x0_Cohort_ID.value_counts().to_dict()); ec = pd.to_numeric(E.x0_cortisol, errors="coerce"); print("external cortisol median by group:", ec.groupby(E.x0_Cohort_ID).median().round(3).to_dict(), flush=True)
    print(f"cortisol medians, main cohort: {cor.groupby(grp).median().round(1).to_dict()}")


def rank(X, y, seed, reps=10):
    """Mean random-forest importance over repeated fits. The paper used permutation importance."""
    return np.mean([RandomForestClassifier(500, max_features="sqrt", min_samples_leaf=3, random_state=1000 * seed + r, n_jobs=1).fit(X, y).feature_importances_ for r in range(reps)], axis=0)


def panel(X, y, serum, urine, size, seed, reps):
    Z = fill(X, X[:1])[0]; top = lambda c: np.array(c)[np.argsort(-rank(Z[:, c], y, seed, reps))[: size // 2]]; return np.r_[top(serum), top(urine)]


def enet(A, y, B):
    A, B = fill(A, B); m = LogisticRegressionCV(Cs=np.logspace(-2.5, 1, 8), cv=5, penalty="elasticnet", solver="saga", l1_ratios=[.1, .5, .9], scoring="neg_log_loss", max_iter=3000, tol=1e-3); return m.fit(A, y).decision_function(B)


def repeat(X, y, serum, urine, size, seed, when, reps=10, fixed=None):
    """One repeat of ten-fold cross-validation. `when` = the panel is ranked on "all" people or "fold"."""
    p = np.zeros(len(y))
    for f, (tr, te) in enumerate(StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y)):
        c = fixed if when == "all" else panel(X[tr], y[tr], serum, urine, size, 100 * seed + f, reps); p[te] = enet(X[tr][:, c], y[tr], X[te][:, c])
    return p


def oxford(d, jobs, perms, rows):
    O = pd.read_excel(get(OXFORD, f"{d}/oxford/metabolomics.xlsx")); y = (O.Class == "Long_Covid").astype(int).values; cols = list(O.columns); stop = cols.index("Conc NfL (pg/mL)")
    s = [c for c in cols if str(c).startswith("S[")]; u = [c for c in cols if str(c).startswith("U[")]; t = [c for c in cols[:stop] if c not in s + u + ["ID", "Class"]]; print(f"\nOxford: serum {len(s)} + targeted {len(t)}, urine {len(u)} variables (paper: 120 + 23, 309)")
    X = O[s + t + u].apply(pd.to_numeric, errors="coerce").values; serum, urine = list(range(len(s + t))), list(range(len(s + t), X.shape[1])); L = lambda q, P, **k: line(rows, "Dunstan 2026", q, y, P, **k)
    for n, c in (("serum", serum), ("urine", urine), ("serum and urine", serum + urine)): L(f"{n}, random forest", np.vstack(Parallel(n_jobs=jobs)(delayed(cv)("rf", X[:, c], y, (q,)) for q in range(10))), model="rf")
    fixed = {z: panel(X, y, serum, urine, z, 7, 50) for z in (10, 20, 28, 40)}
    for z in fixed:
        for w, name in (("all", "ranked on everyone"), ("fold", "ranked inside each fold")):
            n = 20 if z == 28 else 8; L(f"panel of {z}, {name}", np.vstack(Parallel(n_jobs=jobs)(delayed(repeat)(X, y, serum, urine, z, q, w, 5, fixed[z]) for q in range(n))), model="elastic net")
    def null(b):
        yp = np.random.default_rng(b).permutation(y); c = panel(X, yp, serum, urine, 28, b, 10); return roc_auc_score(yp, repeat(X, yp, serum, urine, 28, b, "all", fixed=c)), roc_auc_score(yp, repeat(X, yp, serum, urine, 28, b, "fold", 3))
    N = np.array(Parallel(n_jobs=jobs)(delayed(null)(b) for b in range(perms)))
    for j, name in enumerate(("ranked on everyone", "ranked inside each fold")): rows.append(dict(study="Dunstan 2026", test=f"SHUFFLED LABELS, panel of 28, {name}", auc=N[:, j].mean(), lo=np.percentile(N[:, j], 2.5), hi=np.percentile(N[:, j], 97.5), model="elastic net", cases=65, others=64)); print(rows[-1], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--data-dir", default="geo_data"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--perms", type=int, default=200); ap.add_argument("--only", choices=["klein", "oxford"]); ap.add_argument("--out", default="results/long_covid_published.csv"); a = ap.parse_args(); rows = []
    if a.only != "oxford": klein(a.data_dir, a.jobs, a.perms, rows)
    if a.only != "klein": oxford(a.data_dir, a.jobs, min(a.perms, 100), rows)
    pd.DataFrame(rows).round(5).to_csv(a.out, index=False); print("PUBLISHED DONE")


if __name__ == "__main__":
    main()
