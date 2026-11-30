"""
Shared data preparation and models for experiments.py and test.py.
Same steps as baseline.py: one row per men's tournament game (First Four
dropped), team order randomized once, every input is team A minus team B,
inputs computed only from that season's regular-season games.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

DATA_DIR = "data"
SEED = 42
N_TEST = 5
CS = [1e-3, 1e-2, 1e-1, 1, 10, 100]          # LR: C = 1 / ridge penalty strength
KS = [5, 11, 25, 51, 101, 151, 201, 301]     # kNN: number of neighbors
EPS = 0.01                                   # kNN probabilities clipped to [EPS, 1-EPS]

# Every model: (kind, inputs, grid). The seed rule has no settings.
MODELS = {
    "lr_seed":        ("lr",  ["SeedDiff"]),
    "lr_seed_margin": ("lr",  ["SeedDiff", "MarginDiff"]),
    "lr_all3":        ("lr",  ["SeedDiff", "WinPctDiff", "MarginDiff"]),
    "knn_all3":       ("knn", ["SeedDiff", "WinPctDiff", "MarginDiff"]),
}
NAMES = {
    "seed_rule": "Seed rule",
    "lr_seed": "Logistic regression, seed only (baseline)",
    "lr_seed_margin": "Logistic regression, seed + margin",
    "lr_all3": "Logistic regression, all three",
    "knn_all3": "Nearest neighbors, all three",
}
ORDER = ["seed_rule", "lr_seed", "lr_seed_margin", "lr_all3", "knn_all3"]


def load():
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
    test = df[df.Season.isin(test_seasons)].reset_index(drop=True)
    return df, train, test


def make(kind, setting):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=setting))
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=setting))


def fit_predict(kind, setting, cols, tr, va):
    p = make(kind, setting).fit(tr[cols], tr.y).predict_proba(va[cols])[:, 1]
    return np.clip(p, EPS, 1 - EPS) if kind == "knn" else p


def seed_rule(d):
    return np.where(d.SeedDiff < 0, 1.0, np.where(d.SeedDiff > 0, 0.0, 0.5))


def acc_games(y, p):          # p = 0.5 counts as half correct
    return np.where(p == 0.5, 0.5, ((p > 0.5) == (y == 1)).astype(float))


def ll_games(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def grid(kind):
    return CS if kind == "lr" else KS


def scores(y, probs):
    """Per-game accuracy and log loss for each method."""
    acc = {k: acc_games(y, p) for k, p in probs.items()}
    ll = {k: ll_games(y, p) for k, p in probs.items() if k != "seed_rule"}
    return acc, ll


def intervals(acc, ll, seasons, n_boot=2000, seed=SEED, base="lr_seed"):
    """95% intervals two ways, paired across methods:
    'game'  resamples single games;
    'tourn' resamples whole tournaments (stricter: games in one tournament share teams)."""
    seasons = np.asarray(seasons)
    uniq = np.unique(seasons)
    idx_by = {s: np.flatnonzero(seasons == s) for s in uniq}
    n = len(seasons)
    out = {}
    for level in ["game", "tourn"]:
        rng = np.random.default_rng(seed)
        B = {}
        for _ in range(n_boot):
            if level == "game":
                i = rng.integers(0, n, n)
            else:
                i = np.concatenate([idx_by[s] for s in rng.choice(uniq, len(uniq), replace=True)])
            for k, v in acc.items():
                B.setdefault(f"acc_{k}", []).append(v[i].mean())
                if k != "seed_rule":
                    B.setdefault(f"accgap_{k}", []).append(v[i].mean() - acc["seed_rule"][i].mean())
            for k, v in ll.items():
                B.setdefault(f"ll_{k}", []).append(v[i].mean())
                if k != base:
                    B.setdefault(f"llgap_{k}", []).append(v[i].mean() - ll[base][i].mean())
            if "lr_all3" in ll and "lr_seed_margin" in ll:
                B.setdefault("llgap_all3_vs_seedmargin", []).append(
                    ll["lr_all3"][i].mean() - ll["lr_seed_margin"][i].mean())
        out[level] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}
    return out


def permutation_p(d, n_perm=10000, seed=SEED):
    """Paired permutation test on per-game differences d (e.g. log loss of model
    minus baseline): randomly swap which method each game's score belongs to by
    flipping the sign of d. Two-sided p-value for 'mean difference is zero'."""
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((1 + (null >= obs).sum()) / (n_perm + 1))
