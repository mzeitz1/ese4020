# Beating the Bracket: video script

Matthew Zeitz and Varun Gupta. Target length: about 4:25, under the 5:00 hard limit. One block per slide; the times are where each slide starts and ends.

## Slide 1: Beating the Bracket  (0:00–0:15)

**Matthew:** Hi, I’m Matthew Zeitz.

**Varun:** And I’m Varun Gupta. Our project asks whether machine learning can beat the simplest bracket strategy there is: picking the better seed.

## Slide 2: Can a model beat “the better seed wins”?  (0:15–0:40)

**Matthew:** Every March, the committee seeds each team from 1 to 16 in its region, so the easiest prediction is to pick the better seed. We asked: on tournaments a model has never seen, can a model using seeds, scoring margin and win percentage do better? We measured accuracy, how often the pick wins, and log loss, how good the win probabilities are.

## Slide 3: 40 tournaments, split by time  (0:40–1:05)

**Matthew:** We used Kaggle’s March Machine Learning Mania data: every men’s tournament game since 1985, about 2,500 games. For each game we compute three differences between the teams: seed, regular-season win percentage, and scoring margin. We split by time: 1985 to 2019 for training, and 2021 to 2025 as a test set we used exactly once.

## Slide 4: One rule, four models from our course  (1:05–1:30)

**Varun:** We compared the seed rule with four models from our course: logistic regression on seeds only, which is our baseline; logistic regression on seed and margin; logistic regression on all three inputs; and nearest neighbors. Every setting was tuned by nested cross-validation where each fold is one whole tournament, so a model never sees the tournament it predicts.

## Slide 5: Log loss punishes confident mistakes  (1:30–1:55)

**Varun:** Log loss punishes confident mistakes: giving the winner 90 percent costs 0.11, but giving it 10 percent costs 2.3. Every number gets a 95 percent bootstrap interval, and following our instructor’s feedback we resample whole tournaments, since games in one bracket aren’t independent. If a difference’s interval includes zero, it’s a tie.

## Slide 6: Accuracy: everyone ties at about 71%  (1:55–2:10)

**Matthew:** Our first result: on accuracy, everyone ties at about 71 percent. The models almost never disagree with the seeds, and when they do, they’re right only about half the time.

## Slide 7: Better probabilities, mostly from scoring margin  (2:10–2:35)

**Matthew:** Where the models help is their probabilities. Adding scoring margin and win percentage lowers log loss from 0.552 to 0.541. It’s a small gain, but its interval stays above zero even when we resample whole tournaments. Almost all of it comes from scoring margin; win percentage adds nothing once margin is known.

## Slide 8: When the model says 70%, it wins about 70%  (2:35–2:55)

**Matthew:** This calibration plot checks those probabilities. When the model says 70 percent, that team wins about 70 percent of the time. The misses are at the extremes: one seeds beat sixteens even more often than our S-shaped curve predicts.

## Slide 9: Locked in, then tested once: still a tie  (2:55–3:25)

**Varun:** Before touching the test set, we locked our models in a GitHub commit. Then we scored 2021 to 2025 once. Again, every method tied the seed rule on accuracy. The log-loss gain didn’t show up, but with only 314 games the error bar is three times bigger than that gain, so the test can’t confirm or rule it out.

## Slide 10: What our results can’t tell you  (3:25–3:50)

**Varun:** Our results have limits. We have only 35 tournaments to learn from and 5 to test on. Our inputs are simple, with no schedule strength, betting lines or injuries. The game has changed since 1985. And we compared several models, though we fixed our main comparison before testing.

## Slide 11: How we used an AI assistant  (3:50–4:05)

**Varun:** A note on AI use. We used Claude, an AI assistant, to help write and debug our code, make figures, and draft the paper and this script. We made the research decisions, ran every experiment, and checked every number and reference ourselves.

## Slide 12: With these models, no.  (4:05–4:25)

**Matthew:** So, can machine learning outpredict the seeds? With these models, no. They tie the seeds on picks, and scoring margin makes their probabilities only slightly better. It seems the committee’s seeds already capture most of what these statistics know.

**Both:** Thanks for watching!

---
Total: 561 words (Matthew 277, Varun 281). At a relaxed 130 words a minute that is about 4.3 minutes; at 140, 4.0.

**Recording tips:** keep the slides full-screen and talk over them; if a take runs past 4:50, trim the Limitations lines first.
