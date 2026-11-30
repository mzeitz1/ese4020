# Beating the Bracket: Can Machine Learning Outpredict NCAA Tournament Seeds?

Final project for an undergraduate machine learning course at Penn, by Matthew Zeitz and Varun Gupta.

**Question.** On tournaments a model has never seen, does it pick men's NCAA tournament winners better than the simple rule "the better seed wins"?

## Results

The paper is [`paper/paper.pdf`](paper/paper.pdf).

**Cross-validated** on 35 tournaments (1985-2019, 2,205 games; each tournament scored by a model tuned and fit on the other 34). Brackets are 95% intervals from resampling whole tournaments.

| Method | Games picked correctly | Log loss |
|---|---|---|
| Seed rule (better seed wins) | 71.4% [70.0, 72.9] | n/a |
| Logistic regression, seed only (baseline) | 71.5% [70.0, 73.1] | 0.552 [0.538, 0.564] |
| Logistic regression, seed + margin | 71.5% [70.0, 73.1] | 0.542 [0.528, 0.555] |
| Logistic regression, all three | 71.2% [69.9, 72.7] | 0.541 [0.526, 0.554] |
| Nearest neighbors, all three | 71.3% [70.0, 72.6] | 0.548 [0.536, 0.560] |

**Final test**, run once on 2021-2025 (314 games) with settings frozen in [`results/frozen_models.json`](results/frozen_models.json) before the test script was written: every method ties the seed rule on accuracy (68.5% to 72.0% vs 70.9%), and the small cross-validated log-loss gain is not confirmed. See [`results/test_table.tex`](results/test_table.tex).

![Cross-validated results](results/fig_cv.png)

## How to reproduce

1. Download the data from the Kaggle competition [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data). This requires a Kaggle account and accepting the competition rules.
2. Put these three files in `data/`:
   - `MNCAATourneySeeds.csv`
   - `MNCAATourneyCompactResults.csv`
   - `MRegularSeasonCompactResults.csv`
3. Install the packages and run the scripts:
   ```
   pip install -r requirements.txt
   python baseline.py      # baseline checkpoint (results/results.json, results/baseline.png)
   python experiments.py   # cross-validation, figures, frozen settings (about 75 s)
   python test.py          # the one-time test on 2021-2025
   ```
4. Build the paper: `cd paper && latexmk -pdf paper.tex`.

The data is released under CC BY 4.0, but the competition rules ask entrants not to redistribute it, so it is not included here.

## AI use

The course permits AI assistance. We used Claude (Anthropic) to help write and debug the code and to draft text. We reviewed the code, ran it ourselves, and checked the results.
