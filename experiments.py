"""
Beating the Bracket: cross-validated experiments on the 35 training tournaments.

Methods (see prep.py): the seed rule, and four models, each scored by nested
leave-one-tournament-out cross-validation (a tournament is held out, the
setting is chosen by leave-one-tournament-out CV on the other 34, the model is
refit on those 34 and predicts the held-out tournament).

Error bars: standard error across tournaments, and 95% paired bootstrap
intervals two ways: resampling games, and resampling whole tournaments
(stricter). Paired permutation tests on per-game log loss for the key
comparisons.

The 2021-2025 test set is NOT used here. This script also writes
results/frozen_models.json: the settings each model will use on the test set.

Usage:  python experiments.py
Output: results/cv.json, results/cv_table.tex, results/fig_cv.png,
        results/fig_calibration.png, results/frozen_models.json
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import prep

OUT = "results"
os.makedirs(OUT, exist_ok=True)

df, train, _ = prep.load()          # test set deliberately ignored
y = train.y.values
train_seasons = np.sort(train.Season.unique())


def choose(kind, cols, d):
    """Setting with the lowest leave-one-tournament-out log loss on d."""
    curve = {}
    for v in prep.grid(kind):
        tot = 0.0
        for s in d.Season.unique():
            tr, va = d[d.Season != s], d[d.Season == s]
            tot += prep.ll_games(va.y.values, prep.fit_predict(kind, v, cols, tr, va)).sum()
        curve[v] = tot / len(d)
    return min(curve, key=curve.get), curve


def nested(kind, cols):
    oof = np.zeros(len(train))
    chosen = {}
    for s in train_seasons:
        tr_idx, va_idx = (train.Season != s).values, (train.Season == s).values
        best, _ = choose(kind, cols, train[tr_idx])
        chosen[int(s)] = best
        oof[va_idx] = prep.fit_predict(kind, best, cols, train[tr_idx], train[va_idx])
    final, curve = choose(kind, cols, train)
    return oof, chosen, final, curve


runs = {k: nested(kind, cols) for k, (kind, cols) in prep.MODELS.items()}
probs = {"seed_rule": prep.seed_rule(train), **{k: v[0] for k, v in runs.items()}}
acc, ll = prep.scores(y, probs)

per = pd.DataFrame({"Season": train.Season, **{f"acc_{k}": v for k, v in acc.items()},
                    **{f"ll_{k}": v for k, v in ll.items()}}).groupby("Season").mean()
se = lambda col: float(per[col].std(ddof=1) / np.sqrt(len(per)))
ci = prep.intervals(acc, ll, train.Season.values)

perm = {
    "lr_all3_vs_lr_seed": prep.permutation_p(ll["lr_all3"] - ll["lr_seed"]),
    "lr_seed_margin_vs_lr_seed": prep.permutation_p(ll["lr_seed_margin"] - ll["lr_seed"]),
    "lr_all3_vs_lr_seed_margin": prep.permutation_p(ll["lr_all3"] - ll["lr_seed_margin"]),
    "knn_all3_vs_lr_seed": prep.permutation_p(ll["knn_all3"] - ll["lr_seed"]),
}

# Where the all-three model goes against the better seed (unequal seeds only)
unequal = train.SeedDiff.values != 0
p_seed = probs["seed_rule"]
def disagreement(k):
    differ = unequal & ((probs[k] > 0.5) != (p_seed > 0.5))
    return {"games": int(differ.sum()), "share_of_unequal": float(differ.sum() / unequal.sum()),
            "model_right_share": float(acc[k][differ].mean())}

coefs = {}
for k in ["lr_seed_margin", "lr_all3"]:
    kind, cols = prep.MODELS[k]
    m = prep.make(kind, runs[k][2]).fit(train[cols], train.y)
    coefs[k] = dict(zip(cols, m[-1].coef_[0].round(3).tolist()))

res = {
    "train_games": len(train), "train_seasons": len(train_seasons),
    "train_season_range": [int(train_seasons[0]), int(train_seasons[-1])],
    "corr_winpct_margin": float(train.WinPctDiff.corr(train.MarginDiff)),
    "equal_seed_games": int((~unequal).sum()),
    "disagree_with_seed_rule": {k: disagreement(k) for k in ["lr_seed_margin", "lr_all3", "knn_all3"]},
    "standardized_coefs": coefs,
    "permutation_p_logloss": perm,
    "logloss_gap_all3_vs_seed_margin": float(ll["lr_all3"].mean() - ll["lr_seed_margin"].mean()),
    "logloss_gap_all3_vs_seed_margin_ci": {lv: ci[lv]["llgap_all3_vs_seedmargin"] for lv in ci},
    "methods": {},
}
for k in prep.ORDER:
    m = {"name": prep.NAMES[k], "acc": float(acc[k].mean()), "acc_se": se(f"acc_{k}"),
         "acc_ci": {lv: ci[lv][f"acc_{k}"] for lv in ci}}
    if k != "seed_rule":
        _, chosen, final, curve = runs[k]
        m |= {"acc_gap_vs_seed_rule": float(acc[k].mean() - acc["seed_rule"].mean()),
              "acc_gap_ci": {lv: ci[lv][f"accgap_{k}"] for lv in ci},
              "logloss": float(ll[k].mean()), "logloss_se": se(f"ll_{k}"),
              "logloss_ci": {lv: ci[lv][f"ll_{k}"] for lv in ci},
              "chosen_per_outer_fold": {str(a): int(b) for a, b in pd.Series(chosen).value_counts().items()},
              "chosen_on_all_train": final,
              "cv_logloss_by_setting": {str(a): float(b) for a, b in curve.items()}}
        if k != "lr_seed":
            m |= {"logloss_gap_vs_baseline": float(ll[k].mean() - ll["lr_seed"].mean()),
                  "logloss_gap_ci": {lv: ci[lv][f"llgap_{k}"] for lv in ci}}
    res["methods"][k] = m

with open(f"{OUT}/cv.json", "w") as f:
    json.dump(res, f, indent=2)

# Settings frozen for the one-time test (chosen on all 35 training tournaments)
frozen = {"note": "Frozen before the test set was used. Primary comparison: logistic regression "
                  "on all three inputs vs. the seed-only baseline, on log loss; accuracy vs. the seed rule.",
          "models": {k: {"kind": kind, "inputs": cols, "setting": runs[k][2]}
                     for k, (kind, cols) in prep.MODELS.items()}}
with open(f"{OUT}/frozen_models.json", "w") as f:
    json.dump(frozen, f, indent=2)


# ---------------------------------------------------------------- table
def results_table(r, level, path, caption_note=""):
    pct = lambda v: f"{100 * v:.1f}"
    def row(k):
        m = r["methods"][k]
        a = f"{pct(m['acc'])} [{pct(m['acc_ci'][level][0])}, {pct(m['acc_ci'][level][1])}]"
        g = (f"{100 * m['acc_gap_vs_seed_rule']:+.1f} [{100 * m['acc_gap_ci'][level][0]:+.1f}, "
             f"{100 * m['acc_gap_ci'][level][1]:+.1f}]") if "acc_gap_ci" in m else "--"
        lo = (f"{m['logloss']:.3f} [{m['logloss_ci'][level][0]:.3f}, {m['logloss_ci'][level][1]:.3f}]"
              if "logloss" in m else "--")
        lg = (f"{m['logloss_gap_vs_baseline']:+.3f} [{m['logloss_gap_ci'][level][0]:+.3f}, "
              f"{m['logloss_gap_ci'][level][1]:+.3f}]") if "logloss_gap_ci" in m else "--"
        return [a, g, lo, lg]
    short = {"seed_rule": "Seed rule", "lr_seed": r"\quad Seed only (baseline)",
             "lr_seed_margin": r"\quad Seed + margin", "lr_all3": r"\quad All three",
             "knn_all3": r"\quad All three"}
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r" & Accuracy & Accuracy minus & Log loss & Log loss minus \\",
         r"Method & (\%) & seed rule (pts) & & baseline \\", r"\midrule"]
    L.append(f"Seed rule & {' & '.join(row('seed_rule'))} \\\\")
    L.append(r"\textit{Logistic regression} &&&& \\")
    for k in ["lr_seed", "lr_seed_margin", "lr_all3"]:
        L.append(f"{short[k]} & {' & '.join(row(k))} \\\\")
    L.append(r"\textit{Nearest neighbors} &&&& \\")
    L.append(f"{short['knn_all3']} & {' & '.join(row('knn_all3'))} \\\\")
    L += [r"\midrule", r"Coin flip & 50.0 & -- & 0.693 & -- \\", r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")

results_table(res, "tourn", f"{OUT}/cv_table.tex")

# ---------------------------------------------------------------- figures
BLUE, GRAY, ORANGE, INK, INK2, GRID = "#2a78d6", "#8a8984", "#d9822b", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
LABEL = {"seed_rule": "Seed rule", "lr_seed": "LR: seed only (baseline)", "lr_seed_margin": "LR: seed + margin",
         "lr_all3": "LR: all three", "knn_all3": "Nearest neighbors: all three"}


def interval_figure(r, level, path, xl_acc, xl_ll, title_suffix):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    for row_i, k in enumerate(prep.ORDER):
        m = r["methods"][k]
        col = GRAY if k == "seed_rule" else BLUE
        lo, hi = m["acc_ci"][level]
        a1.plot([lo, hi], [row_i, row_i], color=col, lw=2, solid_capstyle="round")
        a1.plot(m["acc"], row_i, "o", ms=7, color=col, mec="white", mew=1.5)
        a1.text(hi + 0.004, row_i, f"{m['acc']:.1%}", va="center", color=INK, fontsize=8.5)
        if "logloss" in m:
            lo, hi = m["logloss_ci"][level]
            a2.plot([lo, hi], [row_i, row_i], color=col, lw=2, solid_capstyle="round")
            a2.plot(m["logloss"], row_i, "o", ms=7, color=col, mec="white", mew=1.5)
            a2.text(hi + 0.003, row_i, f"{m['logloss']:.3f}", va="center", color=INK, fontsize=8.5)
        else:
            a2.text(xl_ll[0] + 0.003, row_i, "gives picks, not probabilities", va="center", color=INK2, fontsize=8)
    for ax in (a1, a2):
        ax.set_yticks(range(len(prep.ORDER)), [LABEL[k] for k in prep.ORDER])
        ax.set_ylim(len(prep.ORDER) - 0.4, -0.6)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.set_xlim(*xl_acc)
    a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    a1.set_xlabel("Share of games picked correctly (95% interval)")
    a1.set_title(f"A. Accuracy, higher is better{title_suffix}", loc="left", color=INK, fontsize=10.5)
    a2.set_xlim(*xl_ll)
    a2.set_xlabel("Log loss (95% interval); coin flip = 0.693")
    a2.set_title(f"B. Log loss, lower is better{title_suffix}", loc="left", color=INK, fontsize=10.5)
    a2.tick_params(labelleft=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)

interval_figure(res, "tourn", f"{OUT}/fig_cv.png", (0.64, 0.79), (0.49, 0.61), "")

# Calibration figure: (A) seed gap vs win rate with the baseline curve, (B) predicted vs actual
fig, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4.0))
tr = train.assign(gap=train.SeedDiff.abs(), better_won=np.where(train.SeedDiff < 0, train.y, 1 - train.y))
obs = tr[tr.gap > 0].groupby("gap").better_won.agg(["mean", "size"])
obs = obs[obs["size"] >= 20]
base = prep.make("lr", runs["lr_seed"][2]).fit(train[["SeedDiff"]], train.y)
gaps = np.arange(1, 16)
b1.plot(gaps, base.predict_proba(pd.DataFrame({"SeedDiff": -gaps}))[:, 1], color=BLUE, lw=2,
        label="Baseline model's prediction")
b1.scatter(obs.index, obs["mean"], s=np.clip(obs["size"] / 2.5, 18, 120), color=GRAY, edgecolor="white",
           linewidth=1.5, zorder=3, label="Actual win rate (dot size = games)")
b1.axhline(0.5, color=INK2, lw=1, ls=":")
b1.set_xlim(0.3, 15.7)
b1.set_ylim(0.35, 1.05)
b1.set_xticks(gaps)
b1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
b1.set_xlabel("Seed gap (e.g. 1 vs 16 = 15)")
b1.set_ylabel("Better seed's win rate")
b1.set_title("A. Bigger seed gap, safer favorite", loc="left", color=INK, fontsize=10.5)
b1.legend(frameon=False, fontsize=8.5, loc="lower right")

edges = np.linspace(0, 1, 11)
calib = {}
for k, col, off in [("lr_seed", GRAY, -0.006), ("lr_all3", BLUE, 0.006)]:
    p = probs[k]
    b = np.clip(np.digitize(p, edges) - 1, 0, 9)
    rows = []
    for j in range(10):
        msk = b == j
        if msk.sum() >= 20:
            pr, ob, nn = p[msk].mean(), y[msk].mean(), int(msk.sum())
            rows.append((pr, ob, nn))
            half = 1.96 * np.sqrt(ob * (1 - ob) / nn)
            b2.errorbar(pr + off, ob, yerr=half, fmt="o", color=col, ms=5, capsize=0, lw=1.2,
                        label=LABEL[k] if j == next(i for i in range(10) if (b == i).sum() >= 20) else None)
    calib[k] = rows
b2.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":", label="Perfect calibration")
b2.set_xlim(0, 1)
b2.set_ylim(0, 1)
b2.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
b2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
b2.set_xlabel("Predicted chance that team A wins (bins of 10 points)")
b2.set_ylabel("How often team A actually won")
b2.set_title("B. Predicted vs. actual (95% intervals)", loc="left", color=INK, fontsize=10.5)
b2.legend(frameon=False, fontsize=8.5, loc="upper left")
for ax in (b1, b2):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_calibration.png", dpi=200, facecolor="white")

res["calibration_bins"] = {k: [[round(a, 3), round(b, 3), c] for a, b, c in v] for k, v in calib.items()}
with open(f"{OUT}/cv.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
