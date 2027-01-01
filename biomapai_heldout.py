#!/usr/bin/env python3
"""
biomapai_heldout.py: BioMapAI's held-out test and published ten-fold design, repeated many times.

The paper reports one held-out test per layer. `heldout_10_fold.py` in the authors' repository
draws it at random over SAMPLES: 15% of the control count from each class (about 10% of the data),
with everything else, unbalanced, used for training. This script repeats that draw so the spread of
a single draw is visible, and compares it with holding out whole PEOPLE.

Arms (every model is the authors' network, 500 epochs)
  sample        held-out samples drawn at random, as published
  participant   held-out people; all of their samples leave the training set
For the combined ("omics") model, two more arms use the same held-out people as `participant`:
  all_data      154-style features re-picked with our ranking on everyone, held-out people included
  nested        features re-picked with the held-out people left out
  tenfold       the published ten-fold: one sample-level held-out draw removed, the rest unbalanced,
                StratifiedKFold(10) over samples, one AUC on the pooled predictions

Every job is saved as it finishes, so an interrupted run resumes.

    python biomapai_heldout.py run --workers 12
    python biomapai_heldout.py summary
"""
import argparse, os, sys, time, multiprocessing as mp
import numpy as np, pandas as pd
from biomapai_network_rerun import LAYERS, choose, combined_matrix, fetch, fit_predict, score_types

PUBLISHED_HELDOUT = dict(omics=0.823, immune=0.785, kegg=0.691, specie=0.715, metabolome=0.764, quest=0.65)
PUBLISHED_TENFOLD = dict(omics=0.915, immune=0.818, kegg=0.72, specie=0.745, metabolome=0.78, quest=0.67)
# Text of the paper, except kegg/metabolome/quest ten-fold and quest held-out, which are read to two
# decimals from the ROC figures saved in the authors' Model_Heldout_GlmNet_Review.ipynb.


def load_all(d, layer):
    """Every usable sample, with no class balancing, as heldout_10_fold.py does."""
    rd = lambda n: pd.read_csv(f"{d}/{n}.csv", index_col=0, low_memory=False)
    meta, score, X = rd("metadata"), rd("score"), rd(layer).T
    ids = X.index.intersection(score.index).intersection(meta.index)
    y = meta.loc[ids, "study_ptorhc"].map({"Control": 0, "MECFS": 1}); ids = y.dropna().index
    X = X.loc[ids].apply(pd.to_numeric, errors="coerce"); X = X.fillna(X.median())
    Y = score.loc[ids].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    return X, Y, y.loc[ids].astype(int).values, meta.loc[ids, "sample_id_tp1"].astype(str).values


def draw(y, g, arm, rep):
    """Boolean mask of held-out samples. Both arms hold out about the same number of samples."""
    r = np.random.default_rng(7000 + rep); h = round((y == 0).sum() * 0.15); out = np.zeros(len(y), bool)
    for c in (0, 1):
        at = np.where(y == c)[0]
        if arm == "sample": out[r.choice(at, h, replace=False)] = True; continue
        for p in r.permutation(np.unique(g[at])):
            if out[at].sum() >= h: break
            out[g == p] = True
    return out


def path(out, *k): return os.path.join(out, "heldout_" + "_".join(map(str, k)) + ".csv")


def jobs(reps, cv_reps):
    J = [("all_data", s) for s in (0, 1, 2)]
    for r in range(reps):
        J += [("held", l, a, r) for l in LAYERS for a in ("sample", "participant")] + [("combined", r)]
    return J + [("tenfold", l, r, k) for r in range(cv_reps) for l in LAYERS for k in range(10)]


def save(f, g, y, p, **extra):
    pd.DataFrame(dict(person=g, y=y, p=p, **extra)).to_csv(f + ".tmp", index=False); os.replace(f + ".tmp", f)


def do(job, d, out, epochs):
    from sklearn.model_selection import StratifiedKFold
    types, dims = score_types(d); kind = job[0]
    if kind == "all_data":
        f = os.path.join(out, f"features_all_data_{job[1]}.csv")
        if not os.path.exists(f):
            pd.DataFrame(choose(d, [], types, dims, job[1], epochs), columns=["layer", "feature"]).to_csv(f, index=False)
        return
    if kind == "held":
        _, l, arm, r = job; f = path(out, l, arm, r)
        if os.path.exists(f): return
        X, Y, y, g = load_all(d, l); te = draw(y, g, arm, r)
        p = fit_predict(X.values[~te], Y.values[~te], y[~te], X.values[te], types, dims, 3000 + r, epochs)
        return save(f, g[te], y[te], p, seen=np.isin(g[te], g[~te]))
    if kind == "tenfold":
        _, l, r, k = job; f = path(out, l, "tenfold", r, k)
        if os.path.exists(f): return
        X, Y, y, g = load_all(d, l); keep = np.where(~draw(y, g, "sample", r))[0]
        tr, te = list(StratifiedKFold(10, shuffle=True, random_state=r).split(keep, y[keep]))[k]; tr, te = keep[tr], keep[te]
        p = fit_predict(X.values[tr], Y.values[tr], y[tr], X.values[te], types, dims, 4000 + r, epochs)
        return save(f, g[te], y[te], p)
    r = job[1]; X, Y, y, g = load_all(d, "omics"); te = draw(y, g, "participant", r)
    for arm in ("all_data", "nested"):
        f = path(out, "omics", arm, r)
        if os.path.exists(f): continue
        if arm == "all_data":
            src = os.path.join(out, f"features_all_data_{r % 3}.csv")
            while not os.path.exists(src): time.sleep(5)
            feats = list(pd.read_csv(src).itertuples(index=False, name=None))
        else:
            feats = choose(d, set(g[te]), types, dims, r % 3, epochs)
            pd.DataFrame(feats, columns=["layer", "feature"]).to_csv(path(out, "features", r), index=False)
        Z = combined_matrix(d, feats, list(X.index))
        save(f, g[te], y[te], fit_predict(Z[~te], Y.values[~te], y[~te], Z[te], types, dims, 3000 + r, epochs))


def worker(q, d, out, epochs):
    os.environ.update(TF_CPP_MIN_LOG_LEVEL="3", CUDA_VISIBLE_DEVICES="-1")
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.get_logger().setLevel("ERROR")
    while True:
        j = q.get()
        if j is None: return
        t = time.time(); do(j, d, out, epochs)
        if time.time() - t > 1: print("done", *j, f"{time.time() - t:.0f}s", flush=True)


def summary(out, dest, draws_dest):
    import glob, re
    from sklearn.metrics import roc_auc_score
    rows = []
    for l in LAYERS:
        for arm in ("sample", "participant", "all_data", "nested"):
            for f in glob.glob(path(out, l, arm, "*")):
                m = re.fullmatch(rf"heldout_{l}_{arm}_(\d+)\.csv", os.path.basename(f))
                if not m: continue
                D = pd.read_csv(f)
                rows.append(dict(layer=l, arm=arm, draw=int(m[1]), auc=roc_auc_score(D.y, D.p), n=len(D), people=D.person.nunique(),
                                 seen_in_training=D.seen.mean() if "seen" in D else np.nan))
        for r in range(1000):
            F = [path(out, l, "tenfold", r, k) for k in range(10)]
            if not all(map(os.path.exists, F)): continue
            P = [pd.read_csv(f) for f in F]; D = pd.concat(P)
            rows.append(dict(layer=l, arm="tenfold", draw=r, auc=roc_auc_score(D.y, D.p), n=len(D), people=D.person.nunique(),
                             fold_mean_auc=np.mean([roc_auc_score(q.y, q.p) for q in P])))
    R = pd.DataFrame(rows).sort_values(["layer", "arm", "draw"]); R.round(5).to_csv(draws_dest, index=False); S = []
    for (l, arm), D in R.groupby(["layer", "arm"]):
        pub = (PUBLISHED_TENFOLD if arm == "tenfold" else PUBLISHED_HELDOUT)[l]
        S.append(dict(layer=l, arm=arm, draws=len(D), mean_auc=D.auc.mean(), sd_of_one_draw=D.auc.std(), p2_5=D.auc.quantile(.025),
                      p97_5=D.auc.quantile(.975), published=pub, share_at_or_above_published=(D.auc >= pub).mean(),
                      mean_n=D.n.mean(), seen_in_training=D.seen_in_training.mean()))
    S = pd.DataFrame(S); S.round(5).to_csv(dest, index=False); print(S.round(3).to_string(index=False))
    W = R.pivot_table(index=["layer", "draw"], columns="arm", values="auc")
    if {"all_data", "nested"} <= set(W):
        q = (W["all_data"] - W["nested"]).dropna(); print(f"combined model, all_data minus nested, paired by draw: {q.mean():.3f} (SD {q.std():.3f}, {len(q)} draws)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "summary"]); ap.add_argument("--data-dir", default="biomapai_input")
    ap.add_argument("--work-dir", default="network_rerun"); ap.add_argument("--out", default="results/biomapai_heldout.csv")
    ap.add_argument("--draws-out", default="results/biomapai_heldout_draws.csv")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--reps", type=int, default=50); ap.add_argument("--cv-reps", type=int, default=10); ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.action == "summary": return summary(a.work_dir, a.out, a.draws_out)
    fetch(a.data_dir); os.makedirs(a.work_dir, exist_ok=True)
    ctx = mp.get_context("spawn"); q = ctx.Queue(); J = jobs(a.reps, a.cv_reps)[: a.limit]
    for j in J: q.put(j)
    for _ in range(a.workers): q.put(None)
    P = [ctx.Process(target=worker, args=(q, a.data_dir, a.work_dir, a.epochs)) for _ in range(a.workers)]
    print(len(J), "jobs", flush=True)
    for p in P: p.start()
    for p in P: p.join()
    if any(p.exitcode for p in P): sys.exit("a worker failed; run again to resume")


if __name__ == "__main__":
    main()
