#!/usr/bin/env python3
"""
biomapai_network_rerun.py: BioMapAI's own network, under its published ten-fold design.

Part 1, layers    Each single layer and the authors' 154-feature combined set, ten-fold,
                  split by sample (as published) and by participant.
Part 2, combined  Does the combined model depend on choosing features with all the data in view?
                  The authors train one network per layer, rank features by SHAP for each of the
                  12 symptom scores, take the top 30 for each score from one chosen layer, and
                  train a final network on the union. Here that whole recipe is run twice on
                  identical participant-level folds:
                    all_data   ranking networks see everyone, including later test participants
                    in_fold    ranking networks see training participants only

Differences from the published code
  * Expected gradients (sampled SHAP values for neural networks) replace KernelSHAP, which would
    take days here. `summary` prints how many of the authors' 154 features are recovered.
  * TensorFlow 2.16+ has no legacy Adam, so the current Adam is used.
  * The score layer's normalisation is the identity, which is how the authors' un-adapted
    layer behaved under Keras 2. Categorical scores are rescaled in WeightsAdjust, as in theirs.

Every job is saved as it finishes, so an interrupted run resumes.

    python biomapai_network_rerun.py run --workers 4
    python biomapai_network_rerun.py summary
"""
import argparse, os, sys, time, multiprocessing as mp
import numpy as np, pandas as pd
from biomapai_split_test import build_score_model, load_inputs, scores_from, y_trans, BASE_URL

LAYERS = ["immune", "quest", "specie", "metabolome", "kegg", "omics"]
SEEDS, FOLDS, TOP = (0, 1, 2), 10, 30
LAYER_FOR_SCORE = ["immune"] * 3 + ["metabolome"] * 2 + ["immune"] * 3 + ["specie", "kegg", "immune", "specie"]


def fetch(d):
    import urllib.request
    os.makedirs(d, exist_ok=True)
    for n in ["metadata", "score"] + LAYERS:
        p = os.path.join(d, n + ".csv")
        if not (os.path.exists(p) and os.path.getsize(p)):
            print("downloading", n, flush=True); urllib.request.urlretrieve(BASE_URL + n + ".csv", p)


def folds(split, y, g, seed):
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if split == "sample":
        return list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(y, y))
    return list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(y, y, g))


def score_types(d):
    """Output types come from the full score table, so every fold builds the same network."""
    Y = pd.read_csv(f"{d}/score.csv", index_col=0).apply(pd.to_numeric, errors="coerce").fillna(0)
    _, types, dims = y_trans(Y.values)
    return types, dims


def targets(Y, types, dims):
    import tensorflow as tf
    return [tf.keras.utils.to_categorical(Y[:, i], num_classes=dims[i]) if t == "categorical" else Y[:, i:i + 1]
            for i, t in enumerate(types)]


def fit_scores(X, Y, types, dims, seed, epochs):
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(X)
    m = build_score_model(X.shape[1], types, dims, tf.keras.regularizers.L2(0.008), tf.keras.optimizers.Adam(0.0005))
    m.fit(sc.transform(X).astype("float32"), targets(Y, types, dims), epochs=epochs, batch_size=64, verbose=0)
    return m, sc


def fit_predict(Xtr, Ytr, ytr, Xte, types, dims, seed, epochs):
    """The full BioMapAI model: omics to 12 scores, then scores to diagnosis."""
    import tensorflow as tf
    m, sc = fit_scores(Xtr, Ytr, types, dims, seed, epochs)
    inp = tf.keras.layers.Input(shape=(Ytr.shape[1],))
    out = tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.l2(0.0008))(inp)
    s = tf.keras.models.Model(inp, out)
    s.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(0.01))
    s.fit(Ytr.astype("float32"), ytr, epochs=max(1, epochs * 2 // 5), batch_size=64, verbose=0)
    scale = np.array([Ytr[:, i].max() if t == "categorical" else 1.0 for i, t in enumerate(types)])
    mse = (((Ytr - scores_from(m, sc.transform(Xtr))) / scale) ** 2).mean(0)
    k, b = s.layers[-1].get_weights(); w = k.ravel() * (1 - mse); w *= k.sum() / (w.sum() + 1e-8)
    return scores_from(m, sc.transform(Xte)) @ w + b[0]


def rank_features(X, Y, wanted, types, dims, seed, epochs, draws=100):
    """Top features for each wanted score, by summed absolute expected gradients."""
    import tensorflow as tf
    m, sc = fit_scores(X, Y, types, dims, seed, epochs)
    Z = sc.transform(X).astype("float32"); rng = np.random.default_rng(seed)

    @tf.function
    def grads(x):
        with tf.GradientTape(persistent=True) as t:
            t.watch(x); o = m(x, training=False); part = [tf.reduce_sum(o[j][:, 0]) for j in wanted]
        return [t.gradient(p, x) for p in part]
    phi = [np.zeros(Z.shape, dtype="float64") for _ in wanted]
    for _ in range(draws):
        bg = Z[rng.integers(0, len(Z), len(Z))]; a = rng.random((len(Z), 1)).astype("float32")
        for p, gr in zip(phi, grads(tf.constant(bg + a * (Z - bg)))): p += gr.numpy() * (Z - bg)
    return {j: np.argsort(-np.abs(p).sum(0))[:TOP] for j, p in zip(wanted, phi)}


def choose(d, exclude, types, dims, seed, epochs):
    """Run the authors' selection recipe, leaving out the listed participants."""
    out = []
    for n in sorted(set(LAYER_FOR_SCORE)):
        X, Y, y, g = load_inputs(d, n, seed)
        keep = ~g.isin(exclude).values
        want = [j for j, l in enumerate(LAYER_FOR_SCORE) if l == n]
        top = rank_features(X.values[keep], Y.values[keep].astype(float), want, types, dims, 500 + seed, epochs)
        out += [(n, X.columns[i]) for i in sorted(set(np.concatenate(list(top.values()))))]
    return out


def combined_matrix(d, feats, ids):
    parts = []
    for n in sorted({f[0] for f in feats}):
        T = pd.read_csv(f"{d}/{n}.csv", index_col=0, low_memory=False).T.apply(pd.to_numeric, errors="coerce")
        parts.append(T.fillna(T.median()).loc[ids, [f[1] for f in feats if f[0] == n]].values)
    return np.hstack(parts).astype(float)


def jobs():
    J = [("select", s) for s in SEEDS]                       # needed by the all_data arm
    for s in SEEDS:
        J += [("combined", s, k) for k in range(FOLDS)]
        J += [("layer", n, sp, s, k) for n in LAYERS for sp in ("participant", "sample") for k in range(FOLDS)]
    return J


def path(out, *k): return os.path.join(out, "_".join(map(str, k)) + ".csv")


def do(job, d, out, epochs):
    types, dims = score_types(d)
    if job[0] == "select":
        f = path(out, "features", "all_data", job[1])
        if not os.path.exists(f):
            pd.DataFrame(choose(d, [], types, dims, job[1], epochs), columns=["layer", "feature"]).to_csv(f, index=False)
        return
    if job[0] == "layer":
        _, n, sp, s, k = job; f = path(out, "oof", n, sp, s, k)
        if os.path.exists(f): return
        X, Y, y, g = load_inputs(d, n, s); tr, te = folds(sp, y.values, g.values, s)[k]
        p = fit_predict(X.values[tr], Y.values[tr].astype(float), y.values[tr], X.values[te], types, dims, 1015 + s, epochs)
        pd.DataFrame(dict(person=g.values[te], y=y.values[te], p=p)).to_csv(f, index=False); return
    _, s, k = job
    X, Y, y, g = load_inputs(d, "omics", s); tr, te = folds("participant", y.values, g.values, s)[k]
    for arm in ("all_data", "in_fold"):
        f = path(out, "oof", arm, "participant", s, k)
        if os.path.exists(f): continue
        if arm == "all_data":
            src = path(out, "features", "all_data", s)
            while not os.path.exists(src): time.sleep(5)
            feats = list(pd.read_csv(src).itertuples(index=False, name=None))
        else:
            feats = choose(d, set(g.values[te]), types, dims, s, epochs)
            pd.DataFrame(feats, columns=["layer", "feature"]).to_csv(path(out, "features", "in_fold", s, k), index=False)
        Z = combined_matrix(d, feats, list(X.index))
        p = fit_predict(Z[tr], Y.values[tr].astype(float), y.values[tr], Z[te], types, dims, 1015 + s, epochs)
        pd.DataFrame(dict(person=g.values[te], y=y.values[te], p=p)).to_csv(f, index=False)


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


def load(out, name, split):
    D = []
    for s in SEEDS:
        for k in range(FOLDS):
            f = path(out, "oof", name, split, s, k)
            if os.path.exists(f): D.append(pd.read_csv(f).assign(seed=s, fold=k))
    return pd.concat(D, ignore_index=True) if D else None


def fold_auc(D, idx=None):
    """Mean of per-fold AUCs. Folds left with one class after resampling are skipped."""
    from sklearn.metrics import roc_auc_score
    D = D if idx is None else D.iloc[idx]
    return np.mean([roc_auc_score(q.y, q.p) for _, q in D.groupby(["seed", "fold"]) if q.y.nunique() == 2])


def boot(Ds, n=1000, seed=0):
    """Resample whole people, the same people for every model, so differences are paired."""
    r = np.random.default_rng(seed); people = np.unique(np.concatenate([D.person.values for D in Ds]))
    at = [D.groupby("person").indices for D in Ds]; B = []
    for _ in range(n):
        pick = r.choice(people, len(people))
        B.append([fold_auc(D, np.concatenate([a[q] for q in pick if q in a])) for D, a in zip(Ds, at)])
    return np.array(B)


def summary(d, out, dest, n):
    rows = []; ci = lambda v: np.percentile(v, [2.5, 97.5])
    for l in LAYERS:
        A, B = load(out, l, "sample"), load(out, l, "participant")
        if A is None or B is None: continue
        b = boot([A, B], n); lo, hi = ci(b[:, 1]); dl, dh = ci(b[:, 0] - b[:, 1])
        rows.append(dict(test="layer", name=l, by_sample=fold_auc(A), by_participant=fold_auc(B), lo=lo, hi=hi,
                         drop=fold_auc(A) - fold_auc(B), drop_lo=dl, drop_hi=dh,
                         folds=B.groupby(["seed", "fold"]).ngroups))
    A, B = load(out, "all_data", "participant"), load(out, "in_fold", "participant")
    if A is not None and B is not None:
        both = set(map(tuple, A[["seed", "fold"]].values)) & set(map(tuple, B[["seed", "fold"]].values))
        A, B = [D[[t in both for t in map(tuple, D[["seed", "fold"]].values)]].reset_index(drop=True) for D in (A, B)]
        b = boot([A, B], n); dl, dh = ci(b[:, 0] - b[:, 1])
        for nm, D, c in (("features chosen on all data", A, b[:, 0]), ("features chosen inside each fold", B, b[:, 1])):
            lo, hi = ci(c); rows.append(dict(test="combined", name=nm, by_participant=fold_auc(D), lo=lo, hi=hi, folds=len(both)))
        rows[-1].update(drop=fold_auc(A) - fold_auc(B), drop_lo=dl, drop_hi=dh)
    T = pd.DataFrame(rows); T.to_csv(dest, index=False); print(T.round(3).to_string(index=False))
    theirs = set(pd.read_csv(f"{d}/omics.csv", index_col=0, usecols=[0]).index)
    for s in SEEDS:
        f = path(out, "features", "all_data", s)
        if os.path.exists(f):
            m = set(pd.read_csv(f).feature); print(f"seed {s}: {len(m)} features chosen, {len(m & theirs)} of the authors' {len(theirs)} recovered")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "summary"]); ap.add_argument("--data-dir", default="biomapai_input")
    ap.add_argument("--work-dir", default="network_rerun"); ap.add_argument("--out", default="results/biomapai_network_rerun.csv")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--limit", type=int, help="run only the first N jobs, for a quick test"); ap.add_argument("--boots", type=int, default=1000)
    a = ap.parse_args()
    if a.action == "summary": return summary(a.data_dir, a.work_dir, a.out, a.boots)
    fetch(a.data_dir); os.makedirs(a.work_dir, exist_ok=True)
    ctx = mp.get_context("spawn"); q = ctx.Queue(); J = jobs()[: a.limit]
    for j in J: q.put(j)
    for _ in range(a.workers): q.put(None)
    P = [ctx.Process(target=worker, args=(q, a.data_dir, a.work_dir, a.epochs)) for _ in range(a.workers)]
    print(len(J), "jobs", flush=True)
    for p in P: p.start()
    for p in P: p.join()
    if any(p.exitcode for p in P): sys.exit("a worker failed; run again to resume")


if __name__ == "__main__":
    main()
