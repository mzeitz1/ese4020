# Beating the Bracket: video script (v2)

Matthew Zeitz and Varun Gupta. 712 words (Matthew 368, Varun 344). Our last take ran 3:30 for 561 words, so this should run about 4:25. Hard limit 5:00; if long, trim slide 10 first.

## Slide 1: Beating the Bracket  (0:00–0:15)

**Matthew:** Hi, I’m Matthew Zeitz.

**Varun:** And I’m Varun Gupta. Every March, millions of people fill out a bracket. We wanted to know whether machine learning can beat the simplest strategy there is.

## Slide 2: Can a model beat “the better seed wins”?  (0:15–0:45)

**Matthew:** Every March, a committee ranks the teams in each region from 1, the best, to 16. The simplest bracket strategy is to always pick the better seed. This chart shows how well that works in the first round: a 1 seed almost never loses, but an 8 versus a 9 is a coin flip. Overall, the better seed wins about 72 percent of the time. Our question: can a model that also knows how each team played all season do better?

## Slide 3: 40 tournaments, split by time  (0:45–1:10)

**Matthew:** We used Kaggle’s data on every men’s tournament game since 1985, about 2,500 games. For each game we give the model three numbers: the difference in seed, in regular-season win percentage, and in average scoring margin. We trained on 1985 to 2019, and saved 2021 to 2025 as a final test we used exactly once.

## Slide 4: One rule, four models from our course  (1:10–1:35)

**Varun:** We compared the seed rule with four models from class. Three are logistic regression, which turns those differences into a win probability; we give it seeds only, seeds plus margin, or all three numbers. The fourth is nearest neighbors, which finds the most similar past games and checks who won. To test fairly, we hide one whole tournament at a time, train on the rest, and predict the one we hid.

## Slide 5: Two scores: right picks, and honest confidence  (1:35–2:05)

**Varun:** We score every method two ways. Accuracy is simple: how often the pick wins. Log loss checks the confidence. Think of a weather forecast: if you say 90 percent chance of rain and it rains, small penalty. If you say 10 percent and it pours, big penalty. This curve shows that penalty. For every number we also make an error bar by resampling whole tournaments. If the error bar on a difference crosses zero, we call it a tie.

## Slide 6: Accuracy: everyone ties at about 71%  (2:05–2:20)

**Matthew:** First result: on picks, everyone ties at about 71 percent. The models agree with the seeds in about 95 percent of games, and when they do go against them, they’re right only about half the time. A coin flip.

## Slide 7: Better probabilities, mostly from scoring margin  (2:20–2:55)

**Matthew:** Where the models do help is their confidence. Adding scoring margin and win percentage lowers log loss from 0.552 to 0.541. That’s small, but the error bar stays above zero, so it’s a real gain, not luck. Almost all of it comes from scoring margin, how many points a team wins by on average. Win percentage adds nothing extra, because teams that win a lot also win by a lot: the two move together.

## Slide 8: When the model says 70%, it wins about 70%  (2:55–3:15)

**Matthew:** Can we trust those percentages? Here we group games by the chance the model gave. If the model is honest, the dots sit on the diagonal. And they do: when it says 70 percent, that team wins about 70 percent of the time. The only misses are at the extremes, where 1 seeds beat 16 seeds even more often than the model expects.

## Slide 9: Locked in, then tested once: still a tie  (3:15–3:50)

**Varun:** Before we ever looked at the test years, we locked our models in a GitHub commit. Then we scored 2021 to 2025, once. On the left is the gain we found in training; on the right, the test. Every model tied the seed rule on picks again. And the probability gain didn’t show up. But notice how wide the test error bars are: with only 314 games, they’re about three times wider than the gain we were looking for, so the test can’t confirm it or rule it out.

## Slide 10: What our results can’t tell you  (3:50–4:10)

**Varun:** Our results have limits. We have only 35 tournaments to learn from and 5 to test on. Our inputs are simple: no strength of schedule, betting lines or injuries. And the game has changed a lot since 1985.

## Slide 11: How we used an AI assistant  (4:10–4:25)

**Varun:** A note on AI use. We used Claude, an AI assistant, to help write and debug our code, make figures, and draft the paper and this script. We made the research decisions, ran every experiment, and checked every number ourselves.

## Slide 12: With these models, no.  (4:25–4:45)

**Matthew:** So, can machine learning outpredict the seeds? With these models, no. They make the same picks, and scoring margin makes their percentages only slightly better. It seems the committee’s seeds already capture most of what these season stats know. So next March, picking the better seed is still a pretty good plan.

**Both:** Thanks for watching!
