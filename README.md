# kaggle-competitions

[![CI](https://github.com/YannickMagayane/kaggle-competitions/actions/workflows/ci.yml/badge.svg)](https://github.com/YannickMagayane/kaggle-competitions/actions/workflows/ci.yml)

My solutions to [Kaggle](https://www.kaggle.com/yannickmagayane) competitions: reproducible code, measured scores, and the experiments that did not work.

## Results

| Competition | Topic | Metric | Cross-validation | Public score |
|---|---|---|---|---|
| [Playground S6E12](playground-s6e12/) | Employee attrition | ROC AUC | 0.837812 | 0.83890, **final 0.83887, rank 258 of 3,524** |
| [Predict Rental Price](playground-predict-rental-price/) | Short-term rental prices | RMSE (lower is better) | 101.74 | 93.87 |
| [PetFinder.my: AI Fur Good](petfinder-ai-fur-good/) | Fundraising app for animal shelters | Jury (risk model: ROC AUC) | 0.815 | no public score |

The public score covers only part of the test data, so the final ranking may differ.

## Long Wait Club, the PetFinder.my entry

[![Pets ordered by their risk of waiting](petfinder-ai-fur-good/app/docs/media/1-pets.png)](https://longwait.rehoboth-services.org)

A working site that puts the pets most likely to wait over 100 days in front of sponsors. With money for 10 pets out of 100, its order reaches 6.4 that really wait, against 2.7 at random. The models run in the visitor's browser, without any AI service.

[Live demo](https://longwait.rehoboth-services.org) · [Video](https://youtu.be/nWHQ203Xnks) · [Notebook](https://www.kaggle.com/code/yannickmagayane/petfinder-adoption-risk) · [Code](petfinder-ai-fur-good/app/) · [Write-up](petfinder-ai-fur-good/app/docs/writeup.md)

## What S6E12 taught me

My stack, chosen on cross-validation, kept its score on the hidden data (0.83890 public, 0.83887 final). The blends tuned on the public leaderboard did not: 0.84160 public became 0.83725.

## Layout

Each competition has its own folder with a README and its Kaggle notebooks (`kernel*/`). Some also have source code (`src/`), tests (`tests/`) or a full web app (`app/`).
Data is not included: the competition rules do not allow redistributing it.

## Contributing

Ideas and fixes are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Author and license

**Yannick Magayane**: [GitHub](https://github.com/YannickMagayane), [Kaggle](https://www.kaggle.com/yannickmagayane), [LinkedIn](https://www.linkedin.com/in/yannick-magayane-8509ba1ab/), [yannickmagayaneyannick@gmail.com](mailto:yannickmagayaneyannick@gmail.com)

Code is released under the [MIT license](LICENSE). Data remains subject to each competition's own license.
