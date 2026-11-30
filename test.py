"""
Beating the Bracket: the one-time final test on the 2021-2025 tournaments.

Reads the settings frozen in results/frozen_models.json (committed before this
script was written or run), refits each model on all 35 training tournaments
(1985-2019), and scores it once on the 314 test games. Intervals are computed
the same two ways as in cross-validation (resampling games, and resampling
whole tournaments; with only five test tournaments the second is rough).

Usage:  python test.py
Output: results/test.json, results/test_table.tex, results/fig_test.png
"""
import json
import numpy as np
import pandas as pd
import prep

OUT = "results"
frozen = json.load(open(f"{OUT}/frozen_models.json"))["models"]

_, train, test = prep.load()
y = test.y.values

probs = {"seed_rule": prep.seed_rule(test)}
for k, m in frozen.items():
    probs[k] = prep.fit_predict(m["kind"], m["setting"], m["inputs"], train, test)
acc, ll = prep.scores(y, probs)
ci = prep.intervals(acc, ll, test.Season.values)

per = pd.DataFrame({"Season": test.Season, **{f"acc_{k}": v for k, v in acc.items()},
                    **{f"ll_{k}": v for k, v in ll.items()}}).groupby("Season").mean()
se = lambda col: float(per[col].std(ddof=1) / np.sqrt(len(per)))

res = {
    "test_seasons": [int(s) for s in sorted(test.Season.unique())],
    "test_games": len(test),
    "games_per_season": {str(k): int(v) for k, v in test.Season.value_counts().sort_index().items()},
    "frozen_settings": {k: m["setting"] for k, m in frozen.items()},
    "permutation_p_logloss": {
        "lr_all3_vs_lr_seed": prep.permutation_p(ll["lr_all3"] - ll["lr_seed"]),
        "lr_seed_margin_vs_lr_seed": prep.permutation_p(ll["lr_seed_margin"] - ll["lr_seed"]),
        "lr_all3_vs_lr_seed_margin": prep.permutation_p(ll["lr_all3"] - ll["lr_seed_margin"]),
        "knn_all3_vs_lr_seed": prep.permutation_p(ll["knn_all3"] - ll["lr_seed"]),
    },
    "per_season": per.round(4).reset_index().to_dict(orient="records"),
    "methods": {},
}
for k in prep.ORDER:
    m = {"name": prep.NAMES[k], "acc": float(acc[k].mean()), "acc_se": se(f"acc_{k}"),
         "acc_ci": {lv: ci[lv][f"acc_{k}"] for lv in ci}}
    if k != "seed_rule":
        m |= {"acc_gap_vs_seed_rule": float(acc[k].mean() - acc["seed_rule"].mean()),
              "acc_gap_ci": {lv: ci[lv][f"accgap_{k}"] for lv in ci},
              "logloss": float(ll[k].mean()), "logloss_se": se(f"ll_{k}"),
              "logloss_ci": {lv: ci[lv][f"ll_{k}"] for lv in ci}}
        if k != "lr_seed":
            m |= {"logloss_gap_vs_baseline": float(ll[k].mean() - ll["lr_seed"].mean()),
                  "logloss_gap_ci": {lv: ci[lv][f"llgap_{k}"] for lv in ci}}
    res["methods"][k] = m

with open(f"{OUT}/test.json", "w") as f:
    json.dump(res, f, indent=2)
prep.results_table(res, "game", f"{OUT}/test_table.tex")
prep.interval_figure(res, "game", f"{OUT}/fig_test.png", (0.60, 0.82), (0.47, 0.65), " (test, 2021-2025)")
print(json.dumps(res, indent=2))
