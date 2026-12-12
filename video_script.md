# Beating the Bracket: video script (v3, final)

Matthew Zeitz and Varun Gupta. 748 words (Matthew 398, Varun 350). The last take ran 3:30 for 561 words, so this should run about 4:40. Hard limit 5:00: time one practice run, and if it goes past 4:50, cut the limitations slide line first.

## Slide 1: Beating the Bracket

**Matthew:** Hi, I’m Matthew Zeitz.

**Varun:** And I’m Varun Gupta. Every March, millions of people fill out a bracket. We wanted to know whether machine learning can beat the simplest strategy there is.

## Slide 2: Can a model beat “the better seed wins”?

**Matthew:** Every March, a committee ranks the teams in each region from 1, the best, to 16. The simplest bracket strategy is to always pick the better seed. In the first round, a 1 seed almost never loses, but an 8 versus a 9 is a coin flip. Overall, the better seed wins about 72 percent of the time. Our question: can a model that also knows how each team played all season do better?

## Slide 3: 40 tournaments, split by time

**Matthew:** We used Kaggle’s data on about 2,500 men’s tournament games since 1985. For each game we give the model three numbers: the difference in seed, in regular-season win percentage, and in average scoring margin. We trained on 1985 to 2019, and saved 2021 to 2025 as a final test we used exactly once.

## Slide 4: One rule, four models from our course

**Varun:** We compared the seed rule with four models from class. Three are logistic regression, which turns those differences into a win probability; we give it seeds only, seeds plus margin, or all three numbers. The fourth is nearest neighbors, which finds the most similar past games and checks who won. To test fairly, we hide one whole tournament at a time, train on the rest, and predict the one we hid.

## Slide 5: Two scores: right picks, and honest confidence

**Varun:** We score every method two ways. Accuracy is simple: how often the pick wins. Log loss checks the confidence. Like a weather forecast: say 90 percent chance of rain and it rains, small penalty; say 10 percent and it pours, big penalty. For every number we also make an error bar by resampling whole tournaments. If the error bar on a difference crosses zero, our data can’t show a difference. That doesn’t prove the two are equal; it just means we can’t tell them apart.

## Slide 6: Accuracy: about 71% for everyone, no improvement shown

**Matthew:** First result: on picks, every method lands at about 71 percent. Our main model was 0.2 points behind the seed rule, with an error bar from minus 1.1 to plus 0.7 points. So we can’t show an accuracy improvement. The models agree with the seeds in about 95 percent of games, and when they go against them, they’re right only about half the time.

## Slide 7: Better probabilities, mostly from scoring margin

**Matthew:** Where the models do help is their confidence. Adding scoring margin and win percentage lowers log loss from 0.552 to 0.541. That’s small, but the error bar stays above zero, so it’s unlikely to be luck. One caveat: that error bar treats our 35 tournaments as independent and alike, and the game has changed since 1985, so the true uncertainty may be a bit larger. Almost all of it comes from scoring margin; win percentage adds little, because teams that win a lot also win by a lot.

## Slide 8: When the model says 70%, it wins about 70%

**Matthew:** Can we trust those percentages? Mostly yes: when the model says 70 percent, that team wins about 70 percent of the time. The misses are at the extremes, where 1 seeds beat 16 seeds even more often than the model expects.

## Slide 9: Locked in, then tested once: no improvement shown

**Varun:** Before we ever looked at the test years, we locked our models in a GitHub commit. Then we scored 2021 to 2025, once. On picks, our main model got 72.0 percent against the seed rule’s 70.9, but the error bar runs from minus 1.1 to plus 3.3 points, so that doesn’t establish an improvement either. And the probability gain didn’t show up. But notice how wide the test error bars are: with only 314 games, they’re about three times wider than the gain we were looking for, so the test can’t confirm it or rule it out.

## Slide 10: What our results can’t tell you

**Varun:** Our limits: only 35 tournaments to learn from and 5 to test on, simple inputs with no schedule strength or betting lines, and a game that has changed since 1985.

## Slide 11: How we used an AI assistant

**Varun:** A note on AI use. We used Claude, an AI assistant, to help write and debug our code, make figures, and draft the paper and this script. We made the research decisions, ran every experiment, and checked every number ourselves.

## Slide 12: Not that we could show

**Matthew:** So, can machine learning outpredict the seeds? Not that we could show. Our models picked within about a point of the seeds, and our error bars can’t show an improvement, though they’re also too wide to prove the models are equal. Scoring margin made the percentages slightly better in training, but five test tournaments are too few to confirm it. It seems the committee’s seeds already capture much of what these season stats know.

**Both:** Thanks for watching!
