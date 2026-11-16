# Beating the Bracket: Can Machine Learning Outpredict NCAA Tournament Seeds?

Final project for an undergraduate machine learning course at Penn (Matthew and Varun).

**Question.** On tournaments a model has never seen, does it pick men's NCAA tournament winners better than the simple rule "the better seed wins"?

## Current status: early paper draft (16 Nov)

Scores from 35 tournaments (1985-2019, 2,205 games), each scored by a model tuned and trained on the other tournaments. Brackets are 95% paired bootstrap intervals.

| Method | Games picked correctly | Log loss |
|---|---|---|
| Seed rule (better seed wins) | 71.4% [69.6, 73.4] | n/a |
| Logistic regression on seed difference (baseline) | 71.5% [69.7, 73.4] | 0.552 [0.533, 0.570] |
| Logistic regression on seed, win %, scoring margin | 71.2% [69.3, 73.2] | 0.541 [0.521, 0.560] |
| k-nearest neighbors on the same three inputs | 71.3% [69.4, 73.2] | 0.548 [0.531, 0.566] |

All four tie on accuracy. Adding win percentage and scoring margin gives better probabilities: log loss falls by 0.011 (95% interval 0.004 to 0.017) versus the baseline. A coin flip scores 0.693. The 2021-2025 tournaments are held out as a final test set and have not been used yet.

The draft paper is in [`paper/draft.pdf`](paper/draft.pdf).

![Results](results/experiments.png)

## How to reproduce

1. Download the data from the Kaggle competition [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data). This requires a Kaggle account and accepting the competition rules.
2. Put these three files in `data/`:
   - `MNCAATourneySeeds.csv`
   - `MNCAATourneyCompactResults.csv`
   - `MRegularSeasonCompactResults.csv`
3. Install the packages and run the scripts (about one minute each):
   ```
   pip install -r requirements.txt
   python baseline.py
   python experiments.py
   ```
4. `baseline.py` writes `results/results.json` and `results/baseline.png` (the baseline checkpoint). `experiments.py` writes `results/experiments.json`, `results/experiments.png` and `results/table.tex` (all four methods).
5. To build the paper: `cd paper && latexmk -pdf draft.tex`.

The data files are not included in this repository; download them from Kaggle as above.

## What the script does

1. Builds one row per men's tournament game from 1985 to 2025, dropping the First Four play-in games.
2. Describes each game by the difference between the two teams in seed, regular-season win percentage and average scoring margin. Only regular-season games from that same season are used, so nothing from the tournament leaks into the inputs.
3. Randomly chooses which team is listed first (fixed seed 42), so the answer is not always "the first team won".
4. Holds out the last five tournaments (2021-2025) as the final test set.
5. On the remaining 35 tournaments, holds out one tournament at a time, tunes and trains the model on the rest, and scores the held-out one.
6. Reports accuracy and log loss, with error bars across tournaments and from a bootstrap over games, and compares against the seed rule.

## Next steps (before 30 Nov)

- Ablation: logistic regression on seed plus scoring margin only.
- Calibration plot for the probability models.
- Break down the games where the models override the better seed.
- Score the final models once on the 2021-2025 test set.
- Confirm the Kaggle data license.

## AI use

The course permits AI assistance. We used Claude (Anthropic) to help write and debug the code and to draft text. We reviewed the code, ran it ourselves, and checked the results.
