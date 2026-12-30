#!/usr/bin/env python3
"""Combine the five split_test_<layer>.csv files, compute statistics,
draw the figure and write REPORT.md.

Also computes, per omics layer, how person-specific the measurements are
(intraclass correlation across repeat samples from the same participant),
to test whether that predicts the size of the leakage effect.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAYER_NAME = {"quest": "Clinical labs", "specie": "Gut species",
              "immune": "Immune cells", "metabolome": "Plasma metabolome",
              "kegg": "Gut gene families"}
ORDER = ["immune", "quest", "kegg", "specie", "metabolome"]

# ---------------------------------------------------------------- load results
frames = []
for f in sorted(glob.glob("results/split_test_*.csv")):
    d = pd.read_csv(f)
    if len(d) >= 60:                 # skip smoke-test leftovers
        frames.append(d)
res = pd.concat(frames, ignore_index=True)
cor = res[res.scaling == "correct"]

def ci(x, mu=None):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.975, n - 1) * se
    out = dict(n=n, mean=m, lo=m - h, hi=m + h)
    if mu is not None:
        out["t"], out["p"] = stats.ttest_1samp(x, mu)
    return out

rows = []
for lay in ORDER:
    if lay not in set(cor.layer): continue
    a = cor[(cor.layer == lay) & (cor.split == "sample")].auc
    b = cor[(cor.layer == lay) & (cor.split == "participant")].auc
    sa, sb = ci(a), ci(b, 0.5)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    nf = int(res.loc[res.layer == lay, "n_feat"].iloc[0])
    rows.append(dict(layer=lay, name=LAYER_NAME.get(lay, lay), n_feat=nf,
                     samp=sa["mean"], samp_lo=sa["lo"], samp_hi=sa["hi"],
                     part=sb["mean"], part_lo=sb["lo"], part_hi=sb["hi"],
                     auc_drop=sa["mean"] - sb["mean"], drop_p=p,
                     part_vs_chance_p=sb["p"], n_folds=sa["n"]))
S = pd.DataFrame(rows).sort_values('auc_drop', ascending=False)

# scaling effect, paired within fold
w = res.pivot_table(index=["layer", "split", "seed", "fold"],
                    columns="scaling", values="auc").dropna()
sdif = (w["theirs"] - w["correct"]).values
st, sp = stats.ttest_1samp(sdif, 0.0)

print("=" * 78)
print(S[["name", "n_feat", "samp", "part", 'auc_drop', "drop_p", "part_vs_chance_p"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(f"\nscaling (theirs-correct) paired: {sdif.mean():+.4f} "
      f"[{np.percentile(sdif,2.5):+.3f},{np.percentile(sdif,97.5):+.3f}] p={sp:.3g} n={len(sdif)}")

# ------------------------------------------- how person-specific is each layer?
# ICC per feature = between-participant variance / total variance, using only
# participants with >= 2 samples. Median across features summarises the layer.
D = "./biomapai_input"
meta = pd.read_csv(os.path.join(D, "metadata.csv"), index_col=0, low_memory=False)
subj = meta["sample_id_tp1"]
icc_rows = []
for lay in ORDER:
    path = os.path.join(D, f"{lay}.csv")
    if not os.path.exists(path): continue
    X = pd.read_csv(path, index_col=0, low_memory=False).T
    ids = X.index.intersection(subj.index)
    X = X.loc[ids].apply(pd.to_numeric, errors="coerce")
    g = subj.loc[ids]
    rep = g.value_counts(); rep = rep[rep >= 2].index
    keep = g.isin(rep)
    Xr, gr = X[keep], g[keep]
    Xr = Xr.loc[:, Xr.notna().mean() > 0.8]
    Xr = Xr.fillna(Xr.median())
    Xr = Xr.loc[:, Xr.std() > 0]
    Xz = (Xr - Xr.mean()) / Xr.std()
    grand = Xz.mean()
    pm = Xz.groupby(gr.values).mean()
    between = ((pm - grand) ** 2).mean()
    within = Xz.groupby(gr.values).var(ddof=1).mean()
    icc = between / (between + within)
    icc_rows.append(dict(layer=lay, name=LAYER_NAME.get(lay, lay),
                         icc_median=float(np.nanmedian(icc)),
                         n_repeat_subj=len(rep), n_feat_used=Xr.shape[1]))
    print(f"  ICC {lay:11} median={np.nanmedian(icc):.3f}  "
          f"({len(rep)} repeat participants, {Xr.shape[1]} features)")
I = pd.DataFrame(icc_rows)
M = S.merge(I[["layer", "icc_median", "n_repeat_subj"]], on="layer", how="left")
if M.icc_median.notna().sum() >= 3:
    rho, prho = stats.spearmanr(M["icc_median"], M['auc_drop'])
    print(f"\nSpearman (person-specificity vs leakage drop): rho={rho:.3f} p={prho:.3g}")
else:
    rho, prho = np.nan, np.nan
M.to_csv("results/summary_by_layer.csv", index=False)

# ------------------------------------------------------------------- figure
# Shows: Leakage by omics layer: dumbbell plot, AUC across, five layers down,
# sample-level vs participant-level splits. Immune cells fall 0.222 to 0.554;
# the other four fall 0.057 to 0.083 and stay above chance.
# Methods:
# 1. BioMapAI's own deep network re-run on the authors' five published input files.
# 2. Each layer: 3 random balanced resamples x 5 cross-validation folds = 15 folds per split scheme.
# 3. "Sample-level" splits folds over samples, as the authors' code does; "participant-level" keeps
#    all of a person's timepoints on one side of the split.
# 4. Points are means over 15 folds; bars are 95% confidence intervals of the mean.
# 5. Dashed line marks chance (AUC 0.5); layers ordered by size of the drop.
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
C_SAMPLE, C_PART, GREY = "#C2412D", "#2E6F9E", "#6B6B6B"
fig, ax = plt.subplots(figsize=(7.2, 3.4))
y = np.arange(len(S))[::-1]
for yi, (_, r) in zip(y, S.iterrows()):
    ax.plot([r["part"], r["samp"]], [yi, yi], color=GREY, lw=1.4, zorder=1)
    ax.plot([r.samp_lo, r.samp_hi], [yi, yi], color=C_SAMPLE, lw=3.5, alpha=.28, zorder=2)
    ax.plot([r.part_lo, r.part_hi], [yi, yi], color=C_PART, lw=3.5, alpha=.28, zorder=2)
    ax.scatter([r.samp], [yi], s=46, color=C_SAMPLE, zorder=4,
               marker="o", edgecolor="white", linewidth=.7)
    ax.scatter([r.part], [yi], s=46, color=C_PART, zorder=4,
               marker="s", edgecolor="white", linewidth=.7)
    ax.text(0.995, yi, f"\u2212{r['auc_drop']:.3f}", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=7, color=GREY)
ax.axvline(0.5, color=GREY, ls=(0, (3, 3)), lw=.9, zorder=0)
ax.text(0.5, -0.85, "chance", ha="center", va="top", fontsize=7, color=GREY)
ax.set_yticks(y)
ax.set_yticklabels([f"{r['name']}\n{r.n_feat:,} features" for _, r in S.iterrows()])
ax.set_xlabel("Area under ROC curve")
ax.set_xlim(0.45, 1.0)
ax.set_ylim(-1.4, len(S) - 0.4)
ax.margins(y=0.04)
top = y[0]
ax.annotate("sample-level split\n(as published)", xy=(S.iloc[0].samp, top),
            xytext=(S.iloc[0].samp + 0.055, top + 0.42), fontsize=8, color=C_SAMPLE,
            ha="left", va="bottom",
            arrowprops=dict(arrowstyle="-", color=C_SAMPLE, lw=.8))
ax.annotate("participant-level split", xy=(S.iloc[0].part, top),
            xytext=(S.iloc[0].part - 0.015, top + 0.42), fontsize=8, color=C_PART,
            ha="right", va="bottom",
            arrowprops=dict(arrowstyle="-", color=C_PART, lw=.8))
ax.text(0.995, len(S) - 0.75, "drop", transform=ax.get_yaxis_transform(),
        ha="right", va="center", fontsize=7, color=GREY, style="italic")
ax.text(0.01, 0.98, "higher = better \u2192", transform=ax.transAxes,
        fontsize=7, color=GREY, ha="left", va="top")
fig.savefig("figures/leakage_by_layer.png")
plt.close(fig)
print("\nwrote leakage_by_layer.png")

# ------------------------------------------------------------------- report
def f3(v): return f"{v:.3f}"
tbl = "\n".join(
    f"| {r['name']} | {r.n_feat:,} | {f3(r.samp)} [{f3(r.samp_lo)}, {f3(r.samp_hi)}] | "
    f"{f3(r.part)} [{f3(r.part_lo)}, {f3(r.part_hi)}] | **{f3(r['auc_drop'])}** | "
    f"{r.drop_p:.2g} | {r.part_vs_chance_p:.2g} |"
    for _, r in S.iterrows())
icc_tbl = "\n".join(
    f"| {r['name']} | {r.icc_median:.3f} | {f3(r['auc_drop'])} |"
    for _, r in M.sort_values('auc_drop', ascending=False).iterrows()
    if pd.notna(r.icc_median))

report = f"""# Repeat-sample leakage in the BioMapAI ME/CFS classifier

**Date:** 30 December 2026
**Subject:** Xiong et al., *Nature Medicine* 2025 — BioMapAI
**Code analysed:** https://github.com/ohlab/BioMapAI
**Reproduction code:** `biomapai_split_test.py` (this folder)

> Provenance: the gut species, plasma metabolome and gut gene-family folds were produced by
> `biomapai_split_test.py` on an Apple Silicon Mac (TensorFlow 2.22). The immune and clinical-lab
> folds were produced earlier by an equivalent implementation of the same pipeline run on Linux,
> and their per-fold rows were transcribed into this folder; their `n_subj_test` column is empty
> as a result. The resume key now includes the layer, so re-running `--layer immune` against the
> existing file would skip every fold; to regenerate from scratch pass a new output path, e.g.
> `--layer immune --out results/split_test_immune_rerun.csv`.

## Summary

BioMapAI's cross-validation splits folds over **samples**, not **participants**. The
cohort contributes repeat samples from the same people across timepoints, so a
participant's samples can sit on both sides of a split. Re-running the authors'
own network on their own published inputs, correcting only the split, reduces
classification performance on every omics layer.

The effect is modest for four layers and severe for one. Immune profiling loses
{f3(S.iloc[0]['auc_drop'])} AUC and is no longer distinguishable from chance. The other four lose
{f3(S['auc_drop'].iloc[1:].min())}–{f3(S['auc_drop'].iloc[1:].max())} and retain a clearly real signal.

## Results

Each layer: BioMapAI's architecture, the authors' hyperparameters (500 epochs,
batch 64, Adam 5e-4, L2 8e-3), 3 balanced resamples x 5 folds = 15 folds per scheme.

| Layer | Features | Sample-level AUC [95% CI] | Participant-level AUC [95% CI] | Drop | p (drop) | p (vs chance) |
|---|---|---|---|---|---|---|
{tbl}

![Leakage by layer](../figures/leakage_by_layer.png)

Mean AUC under each split scheme, with 95% confidence intervals of the mean over
15 folds. Layers ordered by the size of the drop.

## What explains the difference between layers

Leakage does not track feature count: the widest layer ({S.loc[S.n_feat.idxmax(),'name']},
{S.n_feat.max():,} features) shows one of the smallest drops.

A candidate explanation is how *person-specific* each measurement is. If a layer
carries a stable individual signature, a model can identify the person rather
than the disease. Intraclass correlation across repeat samples measures this
directly — the share of variance lying between participants rather than within
them.

| Layer | Person-specificity (median ICC) | Leakage drop |
|---|---|---|
{icc_tbl}

Spearman rank correlation between person-specificity and leakage drop:
**rho = {rho:.3f}, p = {prho:.3g}** (n = {int(M.icc_median.notna().sum())} layers).

## Secondary finding: test-set scaling

`DNN.py`'s `predict()` standardises the test fold using the test fold's own mean
and standard deviation, rather than the training scaler. This cannot be
reproduced on a single new patient, since one sample has no spread to divide by,
and it makes each prediction depend on the other samples scored alongside it.

Measured effect on AUC, paired within fold across all {len(sdif)} folds:
**{sdif.mean():+.4f}, p = {sp:.3g}** — no detectable effect. The network's first layer is
`BatchNormalization`, which appears to absorb the difference. This is a code
correctness problem, not a source of inflated results.

## Third finding: the held-out validation splits the same way

`heldout_10_fold.py` draws its held-out set with `random.sample` over sample IDs,
so the held-out set shares participants with training. Simulating the authors'
own procedure 2,000 times per layer, **69–77% of held-out samples belong to a
participant who also appears in training**.

## What this does not affect

The paper's **independent-cohort validation** (`Validation_Independent_cohorts.ipynb`)
applies pretrained models to four external cohorts — Columbia, Raijmakers and two
others — which are different people entirely. No splitting is involved, so
participant overlap cannot affect those results. That evidence stands.

## Scope and limitations

- 3 resamples per layer, not the authors' 100. Confidence intervals reflect this.
- Run on TensorFlow 2.22 / Keras 3. Two patches were needed: the authors'
  `optimizers.legacy.Adam` no longer exists, and their un-adapted `Normalization`
  layer raises under Keras 3 (it is adapted here on training data only). Neither
  touches the split logic.
- SHAP biomarker rankings were not re-derived under corrected splits. If immune
  features were selected partly for identifying individuals, those rankings may
  shift.
- The person-specificity analysis is post-hoc and correlational across five layers.

## Reproducing

```bash
pip install tensorflow scikit-learn pandas scipy matplotlib
python biomapai_split_test.py --layer immune     # and quest, specie, metabolome, kegg
python analyse_results.py
```
"""
open("reports/REPORT.md", "w").write(report)
print("wrote REPORT.md")
print("wrote summary_by_layer.csv")
