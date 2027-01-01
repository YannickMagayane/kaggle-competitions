# Playground: Predict Rental Price

[Competition page](https://www.kaggle.com/competitions/playground-predict-rental-price), January 1 to 31, 2027. The goal is to predict the price of short-term rentals in 10 European cities, scored with RMSE (lower is better).

## In short

- **Problem:** estimate the price of a listing from its city, place, size, room type and ratings.
- **Model:** blend of eleven LightGBM, XGBoost and CatBoost models.
- **Result:** cross-validation RMSE 102.17, public score 93.91 (January 1, 2027).
- **Tools:** Python, LightGBM, XGBoost, CatBoost, scikit-learn, pandas, SciPy.

## Data

192,681 training rows, 82,578 test rows, 16 features, no missing values and no duplicate listing. Prices have a long tail: half are under 199, 1 % are above 1,039 and the highest is 5,598, so a few listings weigh a lot in the score.

## Method

`kernel_models/train.py` runs on Kaggle with a GPU:

- eleven LightGBM, XGBoost and CatBoost models on the same five folds, most of them on the log price;
- mean price per place (exact point, block, area...), computed inside each training fold;
- fixed numbers of rounds, no early stopping, so no score is tuned on its own validation fold;
- a blend with non-negative weights, scored on a different split than the one used to fit them.

Only my own models are used, no public predictions.

## Results

Out-of-fold RMSE on the 192,681 training rows:

| Model | RMSE |
|---|---|
| LightGBM, log price | 102.45 |
| XGBoost, log price | 102.73 |
| LightGBM, log price, place prices, small trees | 102.74 |
| LightGBM, log price, place prices | 102.83 |
| CatBoost, log price, place prices | 103.24 |
| XGBoost, price, place prices | 103.26 |
| **Blend of the eleven models** | **102.17** |

Public score of the blend: **93.91**. It is lower than the cross-validation score, probably because a few very expensive listings weigh a lot and are spread unevenly.

What did not work: the mean price per place. It makes LightGBM and XGBoost slightly worse, so the coordinates already hold this information.

## Run it

```bash
# put your Kaggle username in kernel_models/kernel-metadata.json first
kaggle kernels push -p kernel_models --accelerator NvidiaTeslaT4

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```
