# kaggle-competitions

My solutions to [Kaggle](https://www.kaggle.com/yannickmagayane) competitions: reproducible code, measured scores, and the experiments that did not work.

## Results

| Competition | Topic | Metric | Cross-validation | Public score |
|---|---|---|---|---|
| [Playground S6E12](playground-s6e12/) | Employee attrition | ROC AUC | 0.837765 | 0.83883 (rank 613 of 2528, December 22) |

The public score covers only part of the test data, so the final ranking may differ.

## What comes next on S6E12

The competition ends on December 31, 2026. Recombining the same predictions has reached its limit (gains under 1e-5 AUC), so the next gains must come from new, different models:

1. **Fix my own models.** They use the validation fold for early stopping, which makes their scores slightly optimistic. Choosing the number of trees inside the training folds gives honest scores and safer stack weights.
2. **Build models that the public banks lack.** Generative models (GenTF, GPT-2) brought the largest new gain. Next: more generative bags with new column orders, encodings of feature pairs, and a deeper neural network trained on GPU.
3. **Study the best public notebook (0.83955).** About 54 teams submit the same score, most likely copied from one public notebook. I will check its license, its cross-validation and whether it keeps the 10-fold models that I exclude, and reuse only what passes the same checks.
4. **Pick two final submissions.** One honest stack chosen on cross-validation, and one bolder version. The final ranking uses the private part of the test data, where scores tuned to the public leaderboard often drop.

Scores above 0.84 on the public leaderboard do not come from any public notebook. These teams made many submissions, which suggests their models are tuned to the public part of the test data.

## Layout

Each competition has its own folder with a README, source code (`src/`) and Kaggle notebooks (`kernel*/`).
Data is not included: the competition rules do not allow redistributing it.

## Contributing

Ideas and fixes are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Author and license

**Yannick Magayane**: [GitHub](https://github.com/YannickMagayane), [Kaggle](https://www.kaggle.com/yannickmagayane), [LinkedIn](https://www.linkedin.com/in/yannick-magayane-8509ba1ab/), [yannickmagayaneyannick@gmail.com](mailto:yannickmagayaneyannick@gmail.com)

Code is released under the [MIT license](LICENSE). Data remains subject to each competition's own license.
