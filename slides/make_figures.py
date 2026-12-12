"""Charts for the video slides. Run from the repo root: python slides/make_figures.py"""
import json, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "."); from prep import load, make
INK, OR, MUTED, BG, GRID = "#14213D", "#E07A1F", "#4A5568", "#FFFFFF", "#E2DED3"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 22, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG})
OUT = "slides/figs/"; import os; os.makedirs(OUT, exist_ok=True)
df, train, test = load()
t = train.assign(hi=train[["WSeedNum","LSeedNum"]].min(axis=1), lo=train[["WSeedNum","LSeedNum"]].max(axis=1))
t["fav"] = t.WSeedNum == t.hi
cv, te = json.load(open("results/cv.json")), json.load(open("results/test.json"))

# 1 first-round matchups
fr = t[t.hi + t.lo == 17].groupby("hi").fav.mean()
fig, ax = plt.subplots(figsize=(16, 6.4))
labels = [f"{s} vs {17-s}" for s in fr.index]
ax.barh(labels, fr.values * 100, color=[INK]*7 + [OR], height=0.62)
for i, v in enumerate(fr.values): ax.text(v*100 + 1, i, f"{v*100:.0f}%", va="center", color=INK, fontsize=22)
ax.invert_yaxis(); ax.set_xlim(0, 108); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%","25%","50%","75%","100%"])
ax.set_xlabel("How often the better seed won, first round, 1985–2019"); ax.axvline(50, color=GRID, lw=2, zorder=0)
fig.tight_layout(); fig.savefig(OUT+"matchups.png", dpi=100); plt.close()

# 2 logistic curve vs actual
u = t[t.hi != t.lo].assign(gap=lambda d: d.lo - d.hi); g = u.groupby("gap").fav.agg(["mean","count"]); g = g[g["count"] >= 50]
m = make("lr", 1).fit(train[["SeedDiff"]], train.y); xs = np.linspace(0, 15, 200)
p = m.predict_proba(pd.DataFrame({"SeedDiff": -xs}))[:, 1]
fig, ax = plt.subplots(figsize=(16, 6.4))
ax.plot(xs, p*100, color=OR, lw=4, label="Model (logistic regression, seed only)")
ax.scatter(g.index, g["mean"]*100, s=160, color=INK, zorder=3, label="What actually happened")
ax.set_xlabel("Seed gap between the two teams (1 vs 16 = gap of 15)"); ax.set_ylabel("Better seed wins")
ax.set_ylim(40, 102); ax.set_yticks([50,60,70,80,90,100]); ax.set_yticklabels([f"{v}%" for v in [50,60,70,80,90,100]])
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", color=GRID)
fig.tight_layout(); fig.savefig(OUT+"curve.png", dpi=100); plt.close()

# 3 log-loss penalty
ps = np.linspace(0.03, 1, 300)
fig, ax = plt.subplots(figsize=(16, 6.4)); ax.plot(ps*100, -np.log(ps), color=INK, lw=4)
for q, c in [(0.9, INK), (0.5, INK), (0.1, OR)]:
    ax.scatter([q*100], [-np.log(q)], s=220, color=c, zorder=3)
    ax.annotate(f"gave winner {q*100:.0f}% → penalty {-np.log(q):.2f}", (q*100, -np.log(q)), xytext=(18, 12), textcoords="offset points", fontsize=22, color=INK)
ax.set_xlabel("Chance the model gave the team that actually won"); ax.set_ylabel("Penalty for that game")
ax.set_xticks([0,25,50,75,100]); ax.set_xticklabels(["0%","25%","50%","75%","100%"]); ax.grid(axis="y", color=GRID)
fig.tight_layout(); fig.savefig(OUT+"penalty.png", dpi=100); plt.close()

# 4 log-loss improvement over baseline, CV vs test
rows = [("Seed + margin", "lr_seed_margin"), ("All three", "lr_all3"), ("Nearest neighbors", "knn_all3")]
fig, axs = plt.subplots(1, 2, figsize=(16, 6.4), sharey=True)
for ax, res, lvl, title in [(axs[0], cv, "tourn", "Cross-validation, 1985–2019 (2,205 games)"), (axs[1], te, "game", "Final test, 2021–2025 (314 games)")]:
    for i, (lab, k) in enumerate(rows):
        mm = res["methods"][k]; gain = -mm["logloss_gap_vs_baseline"]; lo, hi = [-x for x in mm["logloss_gap_ci"][lvl]][::-1]
        real = lo > 0; col = OR if real else MUTED
        ax.plot([lo, hi], [i, i], color=col, lw=5, solid_capstyle="round"); ax.scatter([gain], [i], s=200, color=col, zorder=3)
        ax.text(hi + 0.0015, i, "gain shown" if real else "not shown", va="center", fontsize=20, color=col, fontweight="bold")
    ax.axvline(0, color=INK, lw=2); ax.set_title(title, fontsize=22, color=INK, loc="left"); ax.set_xlim(-0.025, 0.032)
    ax.set_xlabel("Log-loss gain over seed-only model (right = better)", fontsize=19); ax.grid(axis="x", color=GRID)
axs[0].set_yticks(range(3)); axs[0].set_yticklabels([r[0] for r in rows]); axs[0].invert_yaxis()
fig.tight_layout(); fig.savefig(OUT+"gain.png", dpi=100); plt.close()

# 5 calibration (all three)
b = np.array(cv["calibration_bins"]["lr_all3"])
fig, ax = plt.subplots(figsize=(9, 6.4)); ax.plot([0,100],[0,100], color=GRID, lw=3, label="Perfect")
ax.plot(b[:,0]*100, b[:,1]*100, "o-", color=OR, lw=3, ms=12, label="Our model")
ax.set_xlabel("Model said this team wins"); ax.set_ylabel("Team actually won")
for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(OUT+"calibration.png", dpi=100); plt.close()
print("ok")
