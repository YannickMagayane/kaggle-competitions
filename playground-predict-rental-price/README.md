# Playground: Predict Rental Price

[Competition page](https://www.kaggle.com/competitions/playground-predict-rental-price), January 1 to 31, 2027. The goal is to predict the price of short-term rentals in 10 European cities, scored with RMSE (lower is better).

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

First run in progress. Scores are added here once measured.

## Run it

```bash
# put your Kaggle username in kernel_models/kernel-metadata.json first
kaggle kernels push -p kernel_models --accelerator NvidiaTeslaT4

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```
