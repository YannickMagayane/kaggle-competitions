# Playground: Predict Rental Price

[Competition page](https://www.kaggle.com/competitions/playground-predict-rental-price), January 1 to 31, 2027. The goal is to predict the price of short-term rentals in 10 European cities, scored with RMSE (lower is better).

## In short

- **Problem:** estimate the price of a listing from its city, place, size, room type and ratings.
- **Model:** blend of sixteen models: LightGBM, XGBoost, CatBoost and two neural networks.
- **Result:** cross-validation RMSE 102.07, public score 93.89 (January 1, 2027).
- **Tools:** Python, LightGBM, XGBoost, CatBoost, scikit-learn, pandas, SciPy.

## Data

192,681 training rows, 82,578 test rows, 16 features, no missing values and no duplicate listing. Prices have a long tail: half are under 199, 1 % are above 1,039 and the highest is 5,598, so a few listings weigh a lot in the score.

## Method

`kernel_models/train.py` runs on Kaggle with a GPU:

- LightGBM, XGBoost and CatBoost models on the same five folds, most of them on the log price;
- two neural networks, and three LightGBM variants that learn a power of the price or use deeper trees;
- mean price per place (exact point, block, area...), computed inside each training fold;
- fixed numbers of rounds, no early stopping, so no score is tuned on its own validation fold;
- a blend with non-negative weights, scored on a different split than the one used to fit them.

Only my own models are used, no public predictions.

## Results

Out-of-fold RMSE on the 192,681 training rows:

| Model | RMSE |
|---|---|
| LightGBM, log price | 102.45 |
| LightGBM, fourth root of the price | 102.57 |
| XGBoost, log price | 102.73 |
| LightGBM, log price, place prices, small trees | 102.74 |
| LightGBM, log price, place prices | 102.83 |
| Neural network, log price | 102.84 |
| CatBoost, log price, place prices | 103.24 |
| XGBoost, price, place prices | 103.26 |
| Blend of the first eleven models | 102.17 |
| Blend of the sixteen models | 102.09 |
| **Nine models, averaged over seeds (version 4)** | **102.07** |

Ten of the sixteen models keep a weight in the blend, the two networks included.

Public score of the blend: **93.89**, against 93.91 for the first version. It is lower than the cross-validation score, because a few very expensive listings weigh a lot (see below).

### Why the two scores differ

Checked, and it is not a leak or a bug: a model cannot tell training rows from test rows (ROC AUC 0.50). The most expensive 1 % of errors make up 51 % of the squared error, so the score depends on which expensive listings fall in the sample. Fold scores range from 97.3 to 106.3. On random samples the size of a 20 % public part, the same model scores between 93.7 and 114.9 (95 % interval).

### What did not work

- The mean price per place. It makes LightGBM and XGBoost slightly worse, so the coordinates already hold this information.
- Prices of the closest listings in the [original dataset](https://www.kaggle.com/datasets/thedevastator/airbnb-prices-in-european-cities) (CC0), and a model trained on it: 97.92 against 97.86 on the first fold, 101.64 against 101.22 on the second.
- Facts about the surroundings, without prices: number of listings nearby, distance to them, their average profile, difference from them. Each group adds 0.13 to 0.26 to the RMSE of a small LightGBM, on two folds.
- Simpler or more random trees, weights that favour expensive listings, and a second model that corrects the mean: worse, or too small a gain to be sure.

The mean of three seeds lowered the RMSE by 0.15 on the same two folds. Version 4 uses it, for a small gain on the whole blend and the same public score (93.89): the nine most useful models, each trained with five seeds, or eight for the networks.

## Run it

```bash
# put your Kaggle username in kernel_models/kernel-metadata.json first
kaggle kernels push -p kernel_models --accelerator NvidiaTeslaT4

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```
