#!/usr/bin/env python3
"""
gbm_comparison.py — do modern gradient boosters beat random forest on this benchmark?

Same leave-one-cohort-out design over four cohorts and 520 species. Adds
LightGBM, XGBoost and CatBoost alongside the earlier models.

Hyperparameters are deliberately conservative: 762 samples against 520 features
is a small-n / wide-p regime where boosters overfit readily. Shallow trees, low
learning rate, strong subsampling and explicit L1/L2.

Nothing is tuned on the test cohort -- the same settings are used for every fold,
so no information leaks from the held-out cohort.

Usage:  python gbm_comparison.py [--boot 1000]
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from cross_cohort_benchmark import boot_ci
from benchmark_v2_four_cohorts import load_all


def models(seed=0):
    return {
        "logreg": make_pipeline(StandardScaler(),
                    LogisticRegression(C=0.1, max_iter=4000, random_state=seed)),
        "rf": RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
        "lightgbm": LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=20, subsample=0.7, subsample_freq=1,
            colsample_bytree=0.3, reg_alpha=1.0, reg_lambda=5.0,
            random_state=seed, n_jobs=-1, verbose=-1),
        "xgboost": XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=3,
            min_child_weight=5, subsample=0.7, colsample_bytree=0.3,
            reg_alpha=1.0, reg_lambda=5.0, random_state=seed,
            n_jobs=-1, eval_metric="logloss", tree_method="hist"),
        "catboost": CatBoostClassifier(
            iterations=400, learning_rate=0.03, depth=4, l2_leaf_reg=10.0,
            rsm=0.3, random_seed=seed, verbose=0, allow_writing_files=False),
    }


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    coh, named = load_all()
    print(f"four cohorts, {len(named)} species\n")

    rows = []
    for test in coh:
        tr = [k for k in coh if k != test]
        Xtr = pd.concat([coh[k][0] for k in tr]); ytr = pd.concat([coh[k][1] for k in tr])
        Xte, yte = coh[test][0], coh[test][1]
        print(f"--- held out: {test}  (train {len(ytr)}, test {len(yte)})")
        for mn in models().keys():
            aucs, pm = [], np.zeros(len(yte))
            seeds = [0] if mn == "logreg" else [0, 1, 2]
            for s in seeds:
                m = models(s)[mn]
                m.fit(Xtr.values, ytr.values)
                p = m.predict_proba(Xte.values)[:, 1]
                aucs.append(roc_auc_score(yte, p)); pm += p
            pm /= len(aucs)
            lo, hi = boot_ci(yte, pm, a.boot)
            rows.append(dict(test_cohort=test, model=mn, auc=float(np.mean(aucs)),
                             sd=float(np.std(aucs)), lo=lo, hi=hi, n_test=len(yte)))
            print(f"     {mn:9} AUC={np.mean(aucs):.3f} [{lo:.3f},{hi:.3f}]"
                  f"{'  (sd across seeds %.3f)' % np.std(aucs) if len(aucs) > 1 else ''}")

    R = pd.DataFrame(rows)
    R.to_csv("results/gbm_comparison_results.csv", index=False)

    print("\n=== AUC by model and held-out cohort ===")
    piv = R.pivot_table(index="model", columns="test_cohort", values="auc")
    piv["MEAN"] = piv.mean(axis=1)
    piv["WORST"] = piv.drop(columns="MEAN").min(axis=1)
    print(piv.round(3).sort_values("MEAN", ascending=False).to_string())
    print("\nWORST is the lowest AUC across the four held-out cohorts:")
    print("a model that generalises should have a high worst case, not just a high mean.")
    print("\nwrote gbm_comparison_results.csv")


if __name__ == "__main__":
    main()
