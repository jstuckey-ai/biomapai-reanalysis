#!/usr/bin/env python3
"""
deep_learning_test.py — do deep models beat gradient boosting on this data?

Evaluated on the blood metabolome benchmark (the best modality we have), using
the same participant-level splits and the same cross-cohort test, so the numbers
are directly comparable to CatBoost's.

Models
------
  catboost     baseline to beat (0.807 participant-split, 0.707 cross-cohort)
  mlp          plain feed-forward net -- the standard tabular deep baseline,
               and essentially what BioMapAI's own architecture is
  tabpfn       a transformer pre-trained on synthetic tabular tasks; designed for
               small-n wide-p problems and the one deep model with a genuine
               claim to beat boosting here
  cnn_pathway  1D convolutional net over metabolites ORDERED BY BIOCHEMICAL
               PATHWAY. A CNN on arbitrarily ordered columns is meaningless --
               convolution assumes neighbours are related. Sorting by pathway
               creates real locality, which is the only honest way to apply a
               VGG-style architecture to this data.

Why expectations should be low: on tabular data with a few hundred samples,
tree ensembles usually win (Grinsztajn et al. 2022). n=414 with 553 features is
squarely in that regime.

Usage:  python deep_learning_test.py
"""
import re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
import torch
import torch.nn as nn

from metabolome_benchmark import load, prep
from cross_cohort_benchmark import boot_ci

DEV = "cpu"       # these models are tiny; mps gives no benefit and adds flakiness
torch.manual_seed(0)


# ----------------------------------------------------------------- deep models
class MLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(d), nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.5),
            nn.BatchNorm1d(h), nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.5),
            nn.BatchNorm1d(h // 2), nn.Linear(h // 2, 1))

    def forward(self, x): return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    """VGG-style: repeated small convs with pooling, over pathway-ordered features."""
    def __init__(self, d):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(8))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * 8, 1))

    def forward(self, x): return self.head(self.feat(x.unsqueeze(1))).squeeze(-1)


def fit_torch(model, Xtr, ytr, epochs=150, lr=1e-3, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    n = len(yt); bs = min(64, n)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
    return model


def pred_torch(model, X):
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32, device=DEV)))
    return p.cpu().numpy()


def tabpfn_pred(Xtr, ytr, Xte):
    from tabpfn import TabPFNClassifier
    clf = TabPFNClassifier(device=DEV)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


# ----------------------------------------------------------------------- main
def main():
    Xj, yj, gj, Xg, yg, gg, tp, shared = load()

    # pathway order for the CNN
    d = pd.read_excel("metab_data/jci_insight_2022.xlsx",
                      sheet_name="Original Dataset", header=7)
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    path = {norm(b): (str(sp), str(sb)) for b, sp, sb
            in zip(d["BIOCHEMICAL"], d["SUPER PATHWAY"], d["SUB PATHWAY"])}
    order = sorted(shared, key=lambda m: path.get(m, ("zz", "zz")))
    npath = len({path.get(m, ("zz",))[0] for m in shared})
    print(f"{len(shared)} metabolites, {npath} super-pathways -> CNN uses pathway ordering")

    Zj, Zg = prep(Xj)[order], prep(Xg)[order]
    print(f"Jackson {Zj.shape}  Germain {Zg.shape}\n")

    rows = []

    # ---------- 1. within-cohort, participant-level folds (Jackson)
    print("=== WITHIN-COHORT (Jackson, participant-level 5-fold) ===")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    folds = list(cv.split(Zj.values, yj.values, groups=gj.values))
    preds = {k: np.zeros(len(yj)) for k in ["catboost", "mlp", "cnn_pathway", "tabpfn"]}
    for tr, te in folds:
        Xtr, Xte = Zj.values[tr], Zj.values[te]
        ytr = yj.values[tr]
        m = CatBoostClassifier(iterations=400, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
                               rsm=0.3, random_seed=0, verbose=0, allow_writing_files=False)
        m.fit(Xtr, ytr); preds["catboost"][te] = m.predict_proba(Xte)[:, 1]
        preds["mlp"][te] = pred_torch(fit_torch(MLP(Xtr.shape[1]), Xtr, ytr), Xte)
        preds["cnn_pathway"][te] = pred_torch(fit_torch(CNN1D(Xtr.shape[1]), Xtr, ytr), Xte)
        try:
            preds["tabpfn"][te] = tabpfn_pred(Xtr, ytr, Xte)
        except Exception as e:
            preds["tabpfn"][te] = np.nan
            print(f"   tabpfn failed: {type(e).__name__}: {str(e)[:90]}")
    for k, p in preds.items():
        if np.isnan(p).any():
            print(f"  {k:12} skipped"); continue
        auc = roc_auc_score(yj.values, p); lo, hi = boot_ci(yj.values, p, 1000)
        rows.append(dict(eval="within_jackson", model=k, auc=auc, lo=lo, hi=hi))
        print(f"  {k:12} AUC={auc:.3f} [{lo:.3f},{hi:.3f}]")

    # ---------- 2. cross-cohort
    print("\n=== CROSS-COHORT (train Jackson -> test Germain) ===")
    Xtr, ytr, Xte, yte = Zj.values, yj.values, Zg.values, yg.values
    out = {}
    m = CatBoostClassifier(iterations=400, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
                           rsm=0.3, random_seed=0, verbose=0, allow_writing_files=False)
    m.fit(Xtr, ytr); out["catboost"] = m.predict_proba(Xte)[:, 1]
    out["mlp"] = np.mean([pred_torch(fit_torch(MLP(Xtr.shape[1]), Xtr, ytr, seed=s), Xte)
                          for s in range(3)], axis=0)
    out["cnn_pathway"] = np.mean([pred_torch(fit_torch(CNN1D(Xtr.shape[1]), Xtr, ytr, seed=s), Xte)
                                  for s in range(3)], axis=0)
    try:
        out["tabpfn"] = tabpfn_pred(Xtr, ytr, Xte)
    except Exception as e:
        print(f"   tabpfn failed: {type(e).__name__}: {str(e)[:90]}")
    for k, p in out.items():
        auc = roc_auc_score(yte, p); lo, hi = boot_ci(yte, p, 1000)
        rows.append(dict(eval="cross_cohort", model=k, auc=auc, lo=lo, hi=hi))
        print(f"  {k:12} AUC={auc:.3f} [{lo:.3f},{hi:.3f}]")

    pd.DataFrame(rows).to_csv("results/deep_learning_results.csv", index=False)
    print("\nwrote deep_learning_results.csv")


if __name__ == "__main__":
    main()
