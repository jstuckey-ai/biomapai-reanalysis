#!/usr/bin/env python3
"""
biomapai_shap_check.py: does our feature ranking agree with the authors' KernelSHAP ranking?

`biomapai_network_rerun.py` ranks features by expected gradients because KernelSHAP is slow. This
script tests that choice in two ways.

  tables   Compares our expected-gradient rankings, for the four layers used in the combined model,
           with the SHAP tables the authors published (codes/AI/output/shap/*.csv). Their own three
           alternative network shapes give a yardstick: how far do THEIR rankings move when only the
           network changes?
  kernel   On the immune layer, runs shap.KernelExplainer exactly as the authors' notebook does
           (all samples as background, default settings) on the same trained network that the
           expected gradients explain. Any disagreement is then due to the method alone.

`train` needs TensorFlow; `kernel` needs only numpy, pandas and shap, so it can run in a separate
environment.

    python biomapai_shap_check.py train  --workers 10
    python biomapai_shap_check.py kernel --workers 10     # environment with shap installed
    python biomapai_shap_check.py summary
"""
import argparse, os, time, multiprocessing as mp, urllib.request
import numpy as np, pandas as pd

ROOT = "https://raw.githubusercontent.com/ohlab/BioMapAI/main/codes/AI/output/"
LAYERS, SEEDS, TOP = ["immune", "metabolome", "specie", "kegg"], (0, 1, 2), 30
VARIANTS = ["Shap_Model1_64_32_0005", "Shap_Model1_128_32_0008", "Shap_Model2_32_32_0008"]


def fetch_theirs(d):
    os.makedirs(d, exist_ok=True)
    for l in LAYERS:
        for rel, name in [(f"cross_validation/full_model/input/{l}.csv", f"final_{l}.csv"), (f"shap/Scores_Normalized_SHAP_{l}.csv", f"shap_{l}.csv")] + \
                         [(f"shap/{l}_{v}.csv", f"{v}_{l}.csv") for v in VARIANTS]:
            p = os.path.join(d, name)
            if not (os.path.exists(p) and os.path.getsize(p)): urllib.request.urlretrieve(ROOT + rel, p)


def final_inputs(d, theirs, layer):
    """The balanced sample set on which the authors trained their final model and computed SHAP."""
    X = pd.read_csv(f"{theirs}/final_{layer}.csv", index_col=0, low_memory=False).T.apply(pd.to_numeric, errors="coerce")
    Y = pd.read_csv(f"{d}/score.csv", index_col=0).apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    ids = X.index.intersection(Y.index); return X.fillna(X.median()).loc[ids], Y.loc[ids]


def train_one(a):
    layer, seed, d, theirs, out, epochs = a; f = f"{out}/shapcheck_{layer}_{seed}.npz"
    if os.path.exists(f): return
    os.environ.update(TF_CPP_MIN_LOG_LEVEL="3", CUDA_VISIBLE_DEVICES="-1")
    import tensorflow as tf
    try: tf.config.threading.set_intra_op_parallelism_threads(1); tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError: pass
    from biomapai_network_rerun import fit_scores, score_types
    types, dims = score_types(d); X, Y = final_inputs(d, theirs, layer); t = time.time()
    m, sc = fit_scores(X.values, Y.values, types, dims, 900 + seed, epochs); Z = sc.transform(X.values).astype("float32")
    r = np.random.default_rng(seed); phi = np.zeros((12,) + Z.shape)

    @tf.function
    def grads(x):
        with tf.GradientTape(persistent=True) as g:
            g.watch(x); o = m(x, training=False); part = [tf.reduce_sum(o[j][:, 0]) for j in range(12)]
        return [g.gradient(p, x) for p in part]
    draws = 200
    for _ in range(draws):
        bg = Z[r.integers(0, len(Z), len(Z))]; u = r.random((len(Z), 1)).astype("float32")
        for j, gr in enumerate(grads(tf.constant(bg + u * (Z - bg)))): phi[j] += gr.numpy() * (Z - bg) / draws
    W = {f"w{i}": w for i, w in enumerate(m.get_weights())}
    pred = np.column_stack([o[:, 0] for o in m.predict(Z, verbose=0)])
    np.savez(f, Z=Z, eg=np.abs(phi).sum(1), pred=pred, features=np.array(X.columns, dtype=str), acts=np.array(types), n=len(W), **W)
    print("trained", layer, seed, X.shape, f"{time.time() - t:.0f}s", flush=True)


def forward(D):
    """The trained score network in numpy, first output of each of the 12 heads."""
    W = [D[f"w{i}"].astype("float64") for i in range(int(D["n"]))]; acts = list(D["acts"]); eps = 1e-3
    bn = lambda x, w: (x - w[2]) / np.sqrt(w[3] + eps) * w[0] + w[1]; relu = lambda x: np.maximum(x, 0)
    # Keras lists weights layer by layer: BN(4) Dense(2) BN(4) Dense(2) BN(4), then the heads.
    heads = W[16:]; H = []; small = [w for w in heads]
    b = [(small[2 * i], small[2 * i + 1]) for i in range(12)]; o = [(small[24 + 2 * i], small[25 + 2 * i]) for i in range(12)]
    if b[1][0].shape[0] != 32: b, o = [(small[4 * i], small[4 * i + 1]) for i in range(12)], [(small[4 * i + 2], small[4 * i + 3]) for i in range(12)]
    def f(x):
        h = bn(x, W[0:4]); h = bn(relu(h @ W[4] + W[5]), W[6:10]); h = bn(relu(h @ W[10] + W[11]), W[12:16]); out = []
        for (k1, b1), (k2, b2), t in zip(b, o, acts):
            z = relu(h @ k1 + b1) @ k2 + b2
            if t == "categorical": z = z - z.max(1, keepdims=True); e = np.exp(z); out.append(e[:, 0] / e.sum(1))
            elif t == "binary": out.append(1 / (1 + np.exp(-z[:, 0])))
            else: out.append(relu(z[:, 0]))
        return np.column_stack(out)
    return f


def kernel_rows(a):
    f, rows, l1 = a; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    import shap, warnings; warnings.filterwarnings("ignore")
    D = np.load(f); Z = D["Z"].astype("float64"); net = forward(D)
    def chunked(x): return np.vstack([net(x[i:i + 50000]) for i in range(0, len(x), 50000)])
    np.random.seed(int(rows[0])); ex = shap.KernelExplainer(chunked, Z)
    v = ex.shap_values(Z[rows], silent=True, l1_reg=l1, gc_collect=True); v = np.stack(v, -1) if isinstance(v, list) else v
    return rows, v                                                        # samples x features x 12 scores


def kernel(out, workers, seeds, l1):
    for s in seeds:
        f = f"{out}/shapcheck_immune_{s}.npz"; dest = f"{out}/shapcheck_kernel_immune_{s}_{l1}.npz"
        if os.path.exists(dest): continue
        D = np.load(f); gap = np.abs(forward(D)(D["Z"].astype("float64")) - D["pred"]).max()
        if gap > 1e-3: raise SystemExit(f"numpy copy of the network disagrees with TensorFlow by {gap}")
        n = len(D["Z"]); t = time.time(); V = None
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, (rows, v) in enumerate(pool.imap_unordered(kernel_rows, [(f, np.arange(i, min(i + 4, n)), l1) for i in range(0, n, 4)])):
                V = np.zeros((n,) + v.shape[1:]) if V is None else V; V[rows] = v
                if i % 10 == 0: print("seed", s, l1, "block", i, f"{time.time() - t:.0f}s", flush=True)
        np.savez(dest, kernel=np.abs(V).sum(0).T); print("seed", s, l1, "done", f"{time.time() - t:.0f}s", flush=True)


def agree(A, B):
    """Per score: rank correlation and how many of the top 30 are shared. Means over the 12 scores."""
    from pandas import Series
    rho = [Series(a).corr(Series(b), method="spearman") for a, b in zip(A, B)]
    top = [len(set(np.argsort(-a)[:TOP]) & set(np.argsort(-b)[:TOP])) for a, b in zip(A, B)]
    return np.nanmean(rho), np.mean(top)


def summary(d, theirs, out, dest):
    rows = []
    add = lambda layer, comp, pairs, p: rows.append(dict(layer=layer, comparison=comp, pairs=len(pairs), spearman=np.mean([q[0] for q in pairs]),
                                                        shared_of_top30=np.mean([q[1] for q in pairs]), expected_by_chance=TOP * TOP / p))
    for l in LAYERS:
        E = {s: np.load(f"{out}/shapcheck_{l}_{s}.npz") for s in SEEDS}; feats = list(E[0]["features"]); p = len(feats)
        T = lambda n: pd.read_csv(f"{theirs}/{n}_{l}.csv", index_col=0).reindex(columns=feats).fillna(0).values
        main, var = T("shap"), [T(v) for v in VARIANTS]; eg = [E[s]["eg"] for s in SEEDS]
        add(l, "ours (expected gradients) vs authors' SHAP", [agree(e, main) for e in eg], p)
        add(l, "ours vs ours, different seed", [agree(eg[i], eg[j]) for i, j in ((0, 1), (0, 2), (1, 2))], p)
        add(l, "authors' SHAP vs authors' alternative networks", [agree(main, v) for v in var], p)
        add(l, "ours vs authors' alternative networks", [agree(e, v) for e in eg for v in var], p)
        if l == "immune":
            for l1 in ("aic", "False"):
                K = {s: np.load(f"{out}/shapcheck_kernel_immune_{s}_{l1}.npz")["kernel"] for s in SEEDS if os.path.exists(f"{out}/shapcheck_kernel_immune_{s}_{l1}.npz")}
                if not K: continue
                tag = f"KernelSHAP (l1_reg={l1})"
                add(l, f"{tag} vs expected gradients, same network", [agree(K[s], eg[s]) for s in K], p)
                add(l, f"{tag} on our network vs authors' SHAP", [agree(K[s], main) for s in K], p)
                if len(K) > 1: add(l, f"{tag}, different seed", [agree(K[i], K[j]) for i in K for j in K if i < j], p)
    R = pd.DataFrame(rows); R.round(4).to_csv(dest, index=False); print(R.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["train", "kernel", "summary"]); ap.add_argument("--data-dir", default="biomapai_input")
    ap.add_argument("--their-dir", default="biomapai_input/authors_output"); ap.add_argument("--work-dir", default="network_rerun")
    ap.add_argument("--out", default="results/biomapai_shap_check.csv"); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=500); ap.add_argument("--l1", default="aic"); ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    if a.action == "train":
        fetch_theirs(a.their_dir); J = [(l, s, a.data_dir, a.their_dir, a.work_dir, a.epochs) for l in LAYERS for s in SEEDS]
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as p: p.map(train_one, J, chunksize=1)
    elif a.action == "kernel": kernel(a.work_dir, a.workers, a.seeds, False if a.l1 == "False" else a.l1)
    else: summary(a.data_dir, a.their_dir, a.work_dir, a.out)


if __name__ == "__main__":
    main()
