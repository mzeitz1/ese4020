"""
Beating the Bracket: experiments for the early paper draft.

Compares four ways of picking NCAA men's tournament winners, all scored on
tournaments the tuned model never saw (nested leave-one-season-out CV on the
35 training tournaments, 1985-2019):

  1. Seed rule            better seed wins; equal seeds count as half right
  2. LR (seed)            logistic regression on seed difference (course baseline)
  3. LR (all three)       logistic regression on seed, win-percentage and
                          scoring-margin differences
  4. kNN (all three)      k-nearest neighbors on the same three inputs

LR penalty C and kNN's k are each chosen by leave-one-season-out log loss on
the training seasons of each outer fold. Inputs are standardized inside the
pipeline, so scaling is fit on training folds only. The last five tournaments
(2021-2025) are the final test set and are NOT used here.

Usage:  put the three Kaggle CSVs in data/, then run  python experiments.py
Output: results/experiments.json, results/table.tex, results/experiments.png
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR = "data"
OUT_DIR = "results"
SEED = 42
N_TEST = 5
N_BOOT = 2000
CS = [1e-3, 1e-2, 1e-1, 1, 10, 100]          # LR: C = 1 / ridge penalty strength
KS = [5, 11, 25, 51, 101, 151, 201, 301]     # kNN: number of neighbors
EPS = 0.01                                   # kNN probabilities clipped to [EPS, 1-EPS]
ALL3 = ["SeedDiff", "WinPctDiff", "MarginDiff"]

os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- data
# Same preparation as baseline.py.
seeds = pd.read_csv(f"{DATA_DIR}/MNCAATourneySeeds.csv")
tour = pd.read_csv(f"{DATA_DIR}/MNCAATourneyCompactResults.csv")
reg = pd.read_csv(f"{DATA_DIR}/MRegularSeasonCompactResults.csv")

seeds["SeedNum"] = seeds.Seed.str[1:3].astype(int)
seeds["PlayIn"] = seeds.Seed.str.len() > 3
seeds["SeedBase"] = seeds.Seed.str[:3]

w = reg[["Season", "WTeamID", "WScore", "LScore"]].set_axis(["Season", "TeamID", "PF", "PA"], axis=1)
l = reg[["Season", "LTeamID", "LScore", "WScore"]].set_axis(["Season", "TeamID", "PF", "PA"], axis=1)
w["Win"], l["Win"] = 1, 0
g = pd.concat([w, l])
g["Margin"] = g.PF - g.PA
team = (g.groupby(["Season", "TeamID"])
         .agg(WinPct=("Win", "mean"), Margin=("Margin", "mean"))
         .reset_index())

df = tour[["Season", "DayNum", "WTeamID", "LTeamID"]].copy()
for side in ["W", "L"]:
    s = seeds.rename(columns={c: side + c for c in ["TeamID", "SeedNum", "PlayIn", "SeedBase"]})
    df = df.merge(s[["Season", side + "TeamID", side + "SeedNum", side + "PlayIn", side + "SeedBase"]],
                  on=["Season", side + "TeamID"], how="left")
    t = team.rename(columns={c: side + c for c in ["TeamID", "WinPct", "Margin"]})
    df = df.merge(t, on=["Season", side + "TeamID"], how="left")

missing = df[["WSeedNum", "LSeedNum", "WWinPct", "LWinPct"]].isna().any(axis=1)
first_four = df.WPlayIn & df.LPlayIn & (df.WSeedBase == df.LSeedBase)
df = df[~missing & ~first_four].reset_index(drop=True)

rng = np.random.default_rng(SEED)
flip = rng.random(len(df)) < 0.5
sign = np.where(flip, -1, 1)
df["SeedDiff"] = sign * (df.WSeedNum - df.LSeedNum)
df["WinPctDiff"] = sign * (df.WWinPct - df.LWinPct)
df["MarginDiff"] = sign * (df.WMargin - df.LMargin)
df["y"] = (~flip).astype(int)

seasons = np.sort(df.Season.unique())
test_seasons = seasons[-N_TEST:]
train = df[~df.Season.isin(test_seasons)].reset_index(drop=True)
train_seasons = np.sort(train.Season.unique())
y = train.y.values

# ---------------------------------------------------------------- helpers
def logloss_games(yv, p):
    return -(yv * np.log(p) + (1 - yv) * np.log(1 - p))

def acc_games(yv, p):  # p = 0.5 counts as half correct
    return np.where(p == 0.5, 0.5, ((p > 0.5) == (yv == 1)).astype(float))

def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C))

def make_knn(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))

def predict(maker, setting, cols, tr, va, clip):
    m = maker(setting).fit(tr[cols], tr.y)
    p = m.predict_proba(va[cols])[:, 1]
    return np.clip(p, EPS, 1 - EPS) if clip else p

def choose(maker, grid, cols, d, clip):
    """Pick the grid value with the lowest leave-one-season-out log loss on d."""
    curve = {}
    for v in grid:
        tot = 0.0
        for s in d.Season.unique():
            tr, va = d[d.Season != s], d[d.Season == s]
            tot += logloss_games(va.y.values, predict(maker, v, cols, tr, va, clip)).sum()
        curve[v] = tot / len(d)
    return min(curve, key=curve.get), curve

def nested(maker, grid, cols, clip=False):
    """Outer loop: hold out one season, tune on the other 34, predict the held-out one."""
    oof = np.zeros(len(train))
    chosen = {}
    for s in train_seasons:
        tr_idx, va_idx = (train.Season != s).values, (train.Season == s).values
        best, _ = choose(maker, grid, cols, train[tr_idx], clip)
        chosen[int(s)] = best
        oof[va_idx] = predict(maker, best, cols, train[tr_idx], train[va_idx], clip)
    final, curve = choose(maker, grid, cols, train, clip)
    return oof, chosen, final, curve

# ---------------------------------------------------------------- run
p_seed = np.where(train.SeedDiff < 0, 1.0, np.where(train.SeedDiff > 0, 0.0, 0.5))
runs = {
    "lr_seed": nested(make_lr, CS, ["SeedDiff"]),
    "lr_all3": nested(make_lr, CS, ALL3),
    "knn_all3": nested(make_knn, KS, ALL3, clip=True),
}
probs = {"seed_rule": p_seed, **{k: v[0] for k, v in runs.items()}}
names = {"seed_rule": "Seed rule", "lr_seed": "LR (seed)",
         "lr_all3": "LR (all three)", "knn_all3": "kNN (all three)"}

acc = {k: acc_games(y, p) for k, p in probs.items()}
ll = {k: logloss_games(y, p) for k, p in probs.items() if k != "seed_rule"}

# Spread across the 35 held-out seasons
per = pd.DataFrame({"Season": train.Season,
                    **{f"acc_{k}": v for k, v in acc.items()},
                    **{f"ll_{k}": v for k, v in ll.items()}}).groupby("Season").mean()
se = lambda col: float(per[col].std(ddof=1) / np.sqrt(len(per)))

# Paired bootstrap over games: every method is scored on the same resampled games.
brng = np.random.default_rng(SEED)
n = len(train)
B = {f"acc_{k}": [] for k in acc} | {f"ll_{k}": [] for k in ll}
B |= {f"gapacc_{k}": [] for k in runs} | {f"gapll_{k}": [] for k in ["lr_all3", "knn_all3"]}
for _ in range(N_BOOT):
    i = brng.integers(0, n, n)
    for k in acc:
        B[f"acc_{k}"].append(acc[k][i].mean())
    for k in ll:
        B[f"ll_{k}"].append(ll[k][i].mean())
    for k in runs:       # accuracy gap to the seed rule
        B[f"gapacc_{k}"].append(acc[k][i].mean() - acc["seed_rule"][i].mean())
    for k in ["lr_all3", "knn_all3"]:  # log-loss gap to the baseline LR (negative = better)
        B[f"gapll_{k}"].append(ll[k][i].mean() - ll["lr_seed"][i].mean())
ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

lr_all3_final = make_lr(runs["lr_all3"][2]).fit(train[ALL3], train.y)
coefs = dict(zip(ALL3, lr_all3_final[-1].coef_[0].round(3).tolist()))

# Where do the three-input models go against the better seed? (unequal-seed games only)
def disagreement(k):
    unequal = train.SeedDiff.values != 0
    differ = unequal & ((probs[k] > 0.5) != (p_seed > 0.5))
    return {"games": int(differ.sum()), "share_of_unequal_seed_games": float(differ.sum() / unequal.sum()),
            "model_correct_share": float(acc[k][differ].mean()) if differ.any() else None}

res = {
    "corr_winpct_margin_train": float(train.WinPctDiff.corr(train.MarginDiff)),
    "disagree_with_seed_rule": {k: disagreement(k) for k in ["lr_all3", "knn_all3"]},
    "train_games": n, "train_seasons": len(train_seasons),
    "train_season_range": [int(train_seasons[0]), int(train_seasons[-1])],
    "test_seasons_untouched": [int(s) for s in test_seasons],
    "test_games_untouched": int(df.Season.isin(test_seasons).sum()),
    "C_grid": CS, "k_grid": KS, "knn_prob_clip": EPS,
    "lr_all3_standardized_coefs": coefs,
    "methods": {},
}
for k in probs:
    m = {"name": names[k],
         "acc": float(acc[k].mean()), "acc_se_seasons": se(f"acc_{k}"), "acc_boot_ci": ci(B[f"acc_{k}"])}
    if k in ll:
        m |= {"logloss": float(ll[k].mean()), "logloss_se_seasons": se(f"ll_{k}"),
              "logloss_boot_ci": ci(B[f"ll_{k}"])}
    if k in runs:
        _, chosen, final, curve = runs[k]
        m |= {"acc_gap_vs_seed_rule": float(acc[k].mean() - acc["seed_rule"].mean()),
              "acc_gap_boot_ci": ci(B[f"gapacc_{k}"]),
              "chosen_per_outer_fold": {str(a): int(b) for a, b in pd.Series(chosen).value_counts().items()},
              "chosen_on_all_train": final,
              "loso_logloss_by_setting": {str(a): float(b) for a, b in curve.items()}}
    if k in ["lr_all3", "knn_all3"]:
        m |= {"logloss_gap_vs_lr_seed": float(ll[k].mean() - ll["lr_seed"].mean()),
              "logloss_gap_boot_ci": ci(B[f"gapll_{k}"])}
    res["methods"][k] = m

with open(f"{OUT_DIR}/experiments.json", "w") as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))

# ---------------------------------------------------------------- LaTeX table
def pct(v):
    return f"{100 * v:.1f}"

lines = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Method & Accuracy (\%) & Gap to seed rule (pts) & Log loss & Tuned setting \\", r"\midrule"]
for k, m in res["methods"].items():
    a = f"{pct(m['acc'])} [{pct(m['acc_boot_ci'][0])}, {pct(m['acc_boot_ci'][1])}]"
    gap = (f"{100 * m['acc_gap_vs_seed_rule']:+.1f} [{100 * m['acc_gap_boot_ci'][0]:+.1f}, "
           f"{100 * m['acc_gap_boot_ci'][1]:+.1f}]") if "acc_gap_boot_ci" in m else "--"
    lo = (f"{m['logloss']:.3f} [{m['logloss_boot_ci'][0]:.3f}, {m['logloss_boot_ci'][1]:.3f}]"
          if "logloss" in m else "--")
    tuned = {"lr_seed": "C", "lr_all3": "C", "knn_all3": "k"}.get(k)
    setting = f"${tuned} = {m['chosen_on_all_train']:g}$" if tuned else "--"
    lines.append(f"{m['name']} & {a} & {gap} & {lo} & {setting} \\\\")
lines += [r"\midrule", r"Coin flip & 50.0 & -- & 0.693 & -- \\", r"\bottomrule", r"\end{tabular}"]
with open(f"{OUT_DIR}/table.tex", "w") as f:
    f.write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figure
BLUE, GRAY, INK, INK2, GRID = "#2a78d6", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
order = ["seed_rule", "lr_seed", "lr_all3", "knn_all3"]
for r, k in enumerate(order):
    m = res["methods"][k]
    col = GRAY if k == "seed_rule" else BLUE
    lo, hi = m["acc_boot_ci"]
    a1.plot([lo, hi], [r, r], color=col, lw=2, solid_capstyle="round")
    a1.plot(m["acc"], r, "o", ms=8, color=col, mec="white", mew=1.5)
    a1.text(hi + 0.003, r, f"{m['acc']:.1%}", va="center", color=INK, fontsize=9)
    if "logloss" in m:
        lo, hi = m["logloss_boot_ci"]
        a2.plot([lo, hi], [r, r], color=col, lw=2, solid_capstyle="round")
        a2.plot(m["logloss"], r, "o", ms=8, color=col, mec="white", mew=1.5)
        a2.text(hi + 0.003, r, f"{m['logloss']:.3f}", va="center", color=INK, fontsize=9)
    else:
        a2.text(0.505, r, "no probabilities", va="center", color=INK2, fontsize=8.5)
for ax in (a1, a2):
    ax.set_yticks(range(len(order)), [names[k] for k in order])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
a1.set_xlim(0.66, 0.77)
a1.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
a1.set_xlabel("Share of games picked correctly (95% interval)")
a1.set_title("A. Accuracy (higher is better)", loc="left", color=INK, fontsize=11)
a2.set_xlim(0.50, 0.60)
a2.set_xlabel("Log loss (95% interval); coin flip = 0.693")
a2.set_title("B. Log loss (lower is better)", loc="left", color=INK, fontsize=11)
a2.tick_params(labelleft=False)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/experiments.png", dpi=200, facecolor="white")
