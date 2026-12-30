#!/usr/bin/env python3
"""
biomapai_split_test.py — does BioMapAI's reported accuracy survive an honest split?

Re-runs BioMapAI's own deep network (Xiong et al., Nature Medicine 2025) under two
cross-validation schemes:

  sample       -- StratifiedKFold over SAMPLES, as the authors' Cross_validation.py does.
                  A participant with several timepoints can appear in both train and test.
  participant  -- StratifiedGroupKFold grouped on participant, so all of a person's
                  samples land on the same side of the split.

The gap between the two is the performance attributable to repeat-sample leakage.

It also evaluates each trained model under two test-set scalings:

  theirs   -- StandardScaler().fit_transform(x_test), as DNN.py's predict() does:
              the test fold is standardised using its own mean and SD.
  correct  -- the training scaler applied to the test fold.

Both are evaluated from ONE trained model per fold, so the scaling comparison is
exactly paired.

Usage
-----
    python biomapai_split_test.py --layer kegg
    python biomapai_split_test.py --layer immune --seeds 0 1 2 --epochs 500
    python biomapai_split_test.py --layer quest --out quest_results.csv

Layers: immune (311 feat), quest (48), specie (118), metabolome (730), kegg (3959)

Results append to CSV after every fold, so an interrupted run loses nothing and
re-running with the same --out resumes rather than restarting.

Requires: tensorflow, scikit-learn, pandas, scipy
Written for TF 2.16+ / Keras 3. For the authors' original TF 2.15 / Keras 2, see
NOTE-KERAS2 at the bottom of this file.
"""

import argparse, csv, os, sys, time, urllib.request
import numpy as np
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/ohlab/BioMapAI/main/codes/AI/input/"
NEEDED = ["metadata.csv", "score.csv"]
LAYERS = ["immune", "quest", "specie", "metabolome", "kegg"]


# ----------------------------------------------------------------------------- data

def fetch(data_dir, layer):
    """Download the authors' own model inputs if not already present."""
    os.makedirs(data_dir, exist_ok=True)
    for fn in NEEDED + [f"{layer}.csv"]:
        dest = os.path.join(data_dir, fn)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        print(f"  downloading {fn} ...", end="", flush=True)
        t0 = time.time()
        urllib.request.urlretrieve(BASE_URL + fn, dest)
        print(f" {os.path.getsize(dest)/1e6:.1f} MB in {time.time()-t0:.0f}s", flush=True)


def load_inputs(data_dir, layer, seed):
    """Align omics / symptom-scores / metadata and balance classes as the authors do.

    The authors downsample the patient group to the number of controls
    (Cross_validation.py: random.sample(patient_id, len(control_id))).
    """
    rd = lambda fn: pd.read_csv(os.path.join(data_dir, fn), index_col=0, low_memory=False)
    meta, score = rd("metadata.csv"), rd("score.csv")
    X = rd(f"{layer}.csv").T                      # files are features x samples

    y0_all = meta["study_ptorhc"].map({"Control": 0, "MECFS": 1})
    subj_all = meta["sample_id_tp1"]              # participant id; sample ids are SAMxxxxxx_tpN

    ids = X.index.intersection(score.index).intersection(meta.index)
    X, Y, y0, g = X.loc[ids], score.loc[ids], y0_all.loc[ids], subj_all.loc[ids]

    rng = np.random.RandomState(seed)
    pid, cid = list(y0[y0 == 1].index), list(y0[y0 == 0].index)
    keep = list(rng.choice(pid, len(cid), replace=False)) + cid

    X = X.loc[keep].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    Y = Y.loc[keep].apply(pd.to_numeric, errors="coerce").fillna(0)
    return X, Y, y0.loc[keep], g.loc[keep]


# ------------------------------------------------------------------- their architecture

def y_type(y):
    u = len(np.unique(y))
    return "binary" if u == 2 else ("categorical" if u < 6 else "continuous")


def y_trans(y):
    """Split the 12 symptom scores into per-output targets, as YDataProcessor does."""
    import tensorflow as tf
    y = np.asarray(y)
    out, types = [], []
    for i in range(y.shape[1]):
        yi = y[:, i].reshape(-1, 1)
        t = y_type(yi)
        types.append(t)
        out.append(tf.keras.utils.to_categorical(yi, num_classes=len(np.unique(yi)))
                   if t == "categorical" else yi)
    return out, types, [o.shape[1] for o in out]


def build_score_model(input_dim, types, dims, reg, opt):
    """DNN.py ModelConstruct.build_model: shared 64->32 trunk, one 8-unit branch per score."""
    import tensorflow as tf
    inp = tf.keras.layers.Input(shape=(input_dim,))
    h = tf.keras.layers.BatchNormalization()(inp)
    h = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg)(h)
    h = tf.keras.layers.Dropout(0.5)(h)
    h = tf.keras.layers.BatchNormalization()(h)
    h = tf.keras.layers.Dense(32, activation="relu", kernel_regularizer=reg)(h)
    h = tf.keras.layers.Dropout(0.5)(h)
    trunk = tf.keras.layers.BatchNormalization()(h)

    outs, losses = [], []
    for i, t in enumerate(types):
        loss, act = (("binary_crossentropy", "sigmoid") if t == "binary" else
                     ("categorical_crossentropy", "softmax") if t == "categorical" else
                     (tf.keras.losses.Huber(), "relu"))
        b = tf.keras.layers.Dense(8, activation="relu", kernel_regularizer=reg)(trunk)
        outs.append(tf.keras.layers.Dense(dims[i], activation=act, name=f"out{i}")(b))
        losses.append(loss)

    m = tf.keras.models.Model(inputs=inp, outputs=outs)
    m.compile(optimizer=opt, loss=losses)
    return m


def scores_from(model, Xs):
    """OmicScoreModel.predict's reshaping: collapse each output head to one column."""
    pred = model.predict(Xs.astype("float32"), verbose=0)
    out = np.empty((Xs.shape[0], len(pred)))
    for i, yi in enumerate(pred):
        out[:, i] = np.argmax(yi, axis=1) if yi.shape[1] > 1 else yi.flatten()
    return out


def build_score_layer(Ytr, y0tr, epochs=200):
    """DNN.py ScoreLayer: logistic layer mapping the 12 true scores to the diagnosis.

    NOTE: the authors' Normalization layer is never adapt()ed. Keras 3 raises a
    graph-scope error on that, so it is adapted here on TRAINING scores only
    (no leakage). Under Keras 2 an un-adapted layer silently acted as identity.
    """
    import tensorflow as tf
    norm = tf.keras.layers.Normalization(axis=-1)
    norm.adapt(np.asarray(Ytr, dtype="float32"))
    inp = tf.keras.layers.Input(shape=(Ytr.shape[1],))
    out = tf.keras.layers.Dense(1, activation="sigmoid",
                                kernel_regularizer=tf.keras.regularizers.l2(0.0008))(norm(inp))
    m = tf.keras.models.Model(inp, out)
    m.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(0.01))
    m.fit(np.asarray(Ytr, dtype="float32"), np.asarray(y0tr),
          epochs=epochs, verbose=0, batch_size=64)
    return m


def run_fold(xtr, ytr, y0tr, xte, yte, y0te, epochs, seed):
    """Train once; return {scaling: (auc, acc)} for both test-scaling schemes.

    NOTE: the WeightsAdjust step below uses a plain per-score MSE. The authors'
    mse_list() additionally rescales categorical scores by their max before
    computing MSE, so these weights are not numerically identical to theirs.
    Both split arms use the identical weighting, so the leakage comparison --
    which is a difference between arms -- is unaffected.
    """
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_squared_error, roc_auc_score, accuracy_score

    tf.keras.utils.set_random_seed(seed)
    tf.keras.backend.clear_session()

    # y types are derived from train+test together, as y_preprocess_with_test does
    ytr_all, types, dims = y_trans(np.vstack([ytr, yte]))
    ytr_list = [a[:ytr.shape[0]] for a in ytr_all]

    sc = StandardScaler().fit(xtr)
    xtr_s = sc.transform(xtr)

    sm = build_score_model(xtr.shape[1], types, dims,
                           tf.keras.regularizers.L2(0.008),
                           tf.keras.optimizers.Adam(0.0005))
    sm.fit(xtr_s, ytr_list, epochs=epochs, batch_size=64, verbose=0)

    sl = build_score_layer(ytr, y0tr)

    # WeightsAdjust: reweight the score layer by 1 - per-score MSE on training data
    trs = scores_from(sm, xtr_s)
    w = 1 - np.array([mean_squared_error(np.asarray(ytr)[:, i], trs[:, i])
                      for i in range(ytr.shape[1])])
    dense = [l for l in sl.layers if isinstance(l, tf.keras.layers.Dense)][0]
    lw = dense.get_weights()
    flat = lw[0].flatten()
    new = flat * w
    new = new * (flat.sum() / (new.sum() + 1e-8))
    lw[0] = new.reshape(lw[0].shape)
    dense.set_weights(lw)

    res = {}
    for tag, xte_s in (("theirs",  StandardScaler().fit_transform(xte)),
                       ("correct", sc.transform(xte))):
        p = sl.predict(scores_from(sm, xte_s).astype("float32"), verbose=0).flatten()
        res[tag] = (roc_auc_score(y0te, p), accuracy_score(y0te, (p > 0.5).astype(int)))
    return res


# ----------------------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layer", required=True, choices=LAYERS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=500,
                    help="authors use 500; lower is faster but undertrains")
    ap.add_argument("--data-dir", default="./biomapai_input")
    ap.add_argument("--out", default=None, help="default: results/split_test_<layer>.csv")
    args = ap.parse_args()

    out = args.out or f"results/split_test_{args.layer}.csv"

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import warnings; warnings.filterwarnings("ignore")
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

    print(f"TensorFlow {tf.__version__}")
    print(f"layer={args.layer}  seeds={args.seeds}  folds={args.folds}  epochs={args.epochs}")

    print("data:")
    fetch(args.data_dir, args.layer)

    # resume support
    done = set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        done = set(zip(prev.layer, prev.seed, prev.split, prev.fold))
        print(f"resuming: {len(done)} fold-results already in {out}")
    else:
        with open(out, "w", newline="") as f:
            csv.writer(f).writerow(["layer", "split", "scaling", "seed", "fold",
                                    "auc", "acc", "n_test", "n_feat", "n_subj_test"])

    t0 = time.time()
    for seed in args.seeds:
        X, Y, y0, g = load_inputs(args.data_dir, args.layer, seed)
        print(f"\nseed {seed}: {X.shape[0]} samples x {X.shape[1]} features, "
              f"{g.nunique()} participants, {int(y0.sum())} ME/CFS / {int((1-y0).sum())} control",
              flush=True)

        for split in ["sample", "participant"]:
            if split == "sample":
                cv = StratifiedKFold(args.folds, shuffle=True, random_state=seed)
                it = cv.split(X, y0)
            else:
                cv = StratifiedGroupKFold(args.folds, shuffle=True, random_state=seed)
                it = cv.split(X, y0, groups=g)

            for k, (tr, te) in enumerate(it):
                if (args.layer, seed, split, k) in done:
                    continue
                r = run_fold(X.iloc[tr].values, Y.iloc[tr].values, y0.iloc[tr].values,
                             X.iloc[te].values, Y.iloc[te].values, y0.iloc[te].values,
                             epochs=args.epochs, seed=1015 + seed)
                with open(out, "a", newline="") as f:
                    wr = csv.writer(f)
                    for tag, (auc, acc) in r.items():
                        wr.writerow([args.layer, split, tag, seed, k,
                                     round(auc, 5), round(acc, 5),
                                     len(te), X.shape[1], g.iloc[te].nunique()])
                print(f"  [{(time.time()-t0)/60:5.1f}m] {split:11} fold {k}  "
                      f"AUC theirs={r['theirs'][0]:.3f} correct={r['correct'][0]:.3f}",
                      flush=True)

    summarise(out)


def summarise(out):
    from scipy import stats
    d = pd.read_csv(out)
    c = d[d.scaling == "correct"]
    print("\n" + "=" * 68)
    print(f"RESULTS  ({out})")
    print("=" * 68)
    for layer in c.layer.unique():
        a = c[(c.layer == layer) & (c.split == "sample")].auc
        b = c[(c.layer == layer) & (c.split == "participant")].auc
        if len(a) < 2 or len(b) < 2:
            continue
        t, p = stats.ttest_ind(a, b, equal_var=False)
        t2, p2 = stats.ttest_1samp(b, 0.5)
        nfeat = d.loc[d.layer == layer, "n_feat"].iloc[0]
        print(f"\n{layer}  ({nfeat} features)")
        print(f"  sample split       AUC {a.mean():.3f}  (n={len(a)} folds)")
        print(f"  participant split  AUC {b.mean():.3f}  (n={len(b)} folds)")
        print(f"  drop               {a.mean()-b.mean():+.3f}   Welch p={p:.3g}")
        print(f"  participant vs chance (0.5)      p={p2:.3g}")

    # scaling effect, paired within fold
    w = d.pivot_table(index=["layer", "split", "seed", "fold"],
                      columns="scaling", values="auc").dropna()
    if len(w):
        dif = (w["theirs"] - w["correct"]).values
        t, p = stats.ttest_1samp(dif, 0.0)
        print(f"\ntest-scaling effect (theirs - correct), paired: "
              f"{dif.mean():+.4f}  p={p:.3g}  n={len(dif)}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------- NOTE-KERAS2
# To run the authors' code completely unmodified instead, install their stack:
#
#     pip install "tensorflow-macos==2.15.1"      # Apple Silicon; Python <= 3.11
#     pip install "tensorflow==2.15.*"            # Linux / Intel
#
# and clone https://github.com/ohlab/BioMapAI, then call their own
# codes/AI/module/DNN.py and Cross_validation.py. Under Keras 2 the two patches
# this file carries are unnecessary:
#   - tf.keras.optimizers.legacy.Adam exists (removed in TF 2.16+)
#   - an un-adapted Normalization layer does not raise
# Neither patch touches the split logic, which is what the comparison measures.
