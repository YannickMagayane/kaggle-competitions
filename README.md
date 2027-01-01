# kaggle-competitions

[![CI](https://github.com/YannickMagayane/kaggle-competitions/actions/workflows/ci.yml/badge.svg)](https://github.com/YannickMagayane/kaggle-competitions/actions/workflows/ci.yml)

My solutions to [Kaggle](https://www.kaggle.com/yannickmagayane) competitions: reproducible code, measured scores, and the experiments that did not work.

## Results

| Competition | Topic | Metric | Cross-validation | Public score |
|---|---|---|---|---|
| [Playground S6E12](playground-s6e12/) | Employee attrition | ROC AUC | 0.837812 | 0.83890, **final 0.83887, rank 258 of 3,524** |
| [Predict Rental Price](playground-predict-rental-price/) | Short-term rental prices | RMSE (lower is better) | 102.17 | 93.91 |
| [PetFinder.my: AI Fur Good](petfinder-ai-fur-good/) | Fundraising app for animal shelters | Jury (risk model: ROC AUC) | 0.801 | no public score |

The public score covers only part of the test data, so the final ranking may differ.

## What S6E12 taught me

My stack, chosen on cross-validation, kept its score on the hidden data (0.83890 public, 0.83887 final). The blends tuned on the public leaderboard did not: 0.84160 public became 0.83725.

## Layout

Each competition has its own folder with a README, source code (`src/`) and Kaggle notebooks (`kernel*/`).
Data is not included: the competition rules do not allow redistributing it.

## Contributing

Ideas and fixes are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Author and license

**Yannick Magayane**: [GitHub](https://github.com/YannickMagayane), [Kaggle](https://www.kaggle.com/yannickmagayane), [LinkedIn](https://www.linkedin.com/in/yannick-magayane-8509ba1ab/), [yannickmagayaneyannick@gmail.com](mailto:yannickmagayaneyannick@gmail.com)

Code is released under the [MIT license](LICENSE). Data remains subject to each competition's own license.
