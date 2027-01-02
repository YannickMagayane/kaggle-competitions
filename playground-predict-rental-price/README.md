# Playground: Predict Rental Price

[Competition page](https://www.kaggle.com/competitions/playground-predict-rental-price), January 1 to 31, 2027. The goal is to predict the price of short-term rentals in 10 European cities, scored with RMSE (lower is better).

## In short

- **Problem:** estimate the price of a listing from its city, place, size, room type and ratings.
- **Model:** blend of nine models (LightGBM, XGBoost, CatBoost and three neural networks), then a small correction by group of listings.
- **Result:** cross-validation RMSE 101.74, public score 93.87 (January 2, 2027).
- **Tools:** Python, LightGBM, XGBoost, CatBoost, scikit-learn, pandas, SciPy.

## Data

192,681 training rows, 82,578 test rows, 16 features, no missing values and no duplicate listing. Prices have a long tail: half are under 199, 1 % are above 1,039 and the highest is 5,598, so a few listings weigh a lot in the score.

## Method

`kernel_models/train.py` runs on Kaggle with a GPU:

- nine models on the same five folds, each averaged over several seeds;
- three ways to learn a price with a long tail: the log price, its fourth root, or the price itself with a Tweedie loss;
- how many listings share the same longitude, latitude or distance, counted on train and test, without prices;
- mean price per place, computed inside each training fold (CatBoost only);
- fixed numbers of rounds, no early stopping, so no score is tuned on its own validation fold;
- a blend with non-negative weights, scored on a different split than the one used to fit them;
- a correction for groups of listings priced too low or too high in every fold, learned without the fold it is applied to;
- a check before writing the file: the fold models must disagree as little on the test rows as on the training rows.

Only my own models are used, no public predictions. One network (`nn_two`) also learns from 51,707 real Airbnb listings.

## Results

Out-of-fold RMSE on the 192,681 training rows:

| Model (version 5) | RMSE | Weight in the blend |
|---|---|---|
| LightGBM, Tweedie loss | 102.00 | 0.31 |
| LightGBM, fourth root of the price | 102.14 | 0.15 |
| LightGBM, log price | 102.18 | 0 |
| XGBoost, Tweedie loss | 102.21 | 0 |
| Neural network | 102.28 | 0.09 |
| Neural network, with the real Airbnb listings | 102.37 | 0.27 |
| XGBoost, log price | 102.47 | 0.11 |
| Neural network, log price | 102.85 | 0.01 |
| CatBoost, place prices | 103.87 | 0.06 |
| Blend | 101.81 | |
| **Blend and correction** | **101.74** | |

| Version | CV | Public score |
|---|---|---|
| 1: eleven models | 102.17 | 93.91 |
| 3: sixteen models | 102.09 | 93.89 |
| 4: nine models, averaged over seeds | 102.07 | 93.89 |
| 5, first run: two features were empty on the test rows | 101.74 | 97.78 |
| **5, fixed** | **101.74** | **93.87** |

The correction is a small and uncertain gain: it helps in three folds out of five.

The first run of version 5 had a good cross-validation score and a bad public one. Two features were aligned on the wrong index, so they were missing on every test row. A test and the disagreement check now cover this.

### Why the two scores differ

Checked, and it is not a leak or a bug: a model cannot tell training rows from test rows (ROC AUC 0.50). The most expensive 1 % of errors make up 51 % of the squared error, so the score depends on which expensive listings fall in the sample. Fold scores range from 97.3 to 106.3. On random samples the size of a 20 % public part, the same model scores between 93.7 and 114.9 (95 % interval).

### What did not work

- The mean price per place. It makes LightGBM and XGBoost slightly worse, so the coordinates already hold this information.
- Prices of the closest listings in the [original dataset](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities) (CC0), and a model trained on it: 97.92 against 97.86 on the first fold, 101.64 against 101.22 on the second.
- Facts about the surroundings, without prices: number of listings nearby, distance to them, their average profile, difference from them. Each group adds 0.13 to 0.26 to the RMSE of a small LightGBM, on two folds.
- Simpler or more random trees, weights that favour expensive listings, and a second model that corrects the mean: worse, or too small a gain to be sure.

- Adding the real Airbnb listings to a network alone: 99.62 with them, 99.50 without, on two folds. That network still gets a weight in the blend.

The mean of three seeds lowered the RMSE by 0.15 on the same two folds. Version 4 uses it, for a small gain on the whole blend and the same public score (93.89): the nine most useful models, each trained with five seeds, or eight for the networks.

## Credits

Ideas taken from public notebooks by goodpjw2008, Roman M (helloromiro) and Sefa Çiçek, written again here. Real Airbnb listings: Gyódi and Nawaro, [Zenodo 4446043](https://zenodo.org/records/4446043), CC0.

## Run it

```bash
# put your Kaggle username in kernel_models/kernel-metadata.json first
kaggle kernels push -p kernel_models --accelerator NvidiaTeslaT4

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```
