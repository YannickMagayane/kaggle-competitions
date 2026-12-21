# Playground S6E12: Predicting Employee Attrition

[Competition page](https://www.kaggle.com/competitions/playground-series-s6e12). The goal is to predict the probability of `attrition`, scored with ROC AUC.

## Data

699,689 training rows, 299,867 test rows, 27 features, no missing values, 17.8% attrition.
The most useful features are `burnout_score`, `engagement_score` and `manager_support_score`.

## Results

| Model | 5-fold AUC | Public score |
|---|---|---|
| **Blend of the four models below** | **0.83636** | **0.83762** |
| XGBoost, depth 5 | 0.83629 | not submitted |
| XGBoost, depth 3 | 0.83619 | not submitted |
| LightGBM | 0.83582 | 0.83723 |
| LightGBM with target encoding | 0.83487 | not submitted |

Early stopping uses the validation fold, so cross-validation scores may be slightly optimistic.

[LightGBM notebook on Kaggle](https://www.kaggle.com/code/yannickmagayane/s6e12-lightgbm-cv-0-8358)

### Other experiments

Measured on the first fold only (LightGBM baseline: 0.83595).

| Experiment | AUC |
|---|---|
| Slower LightGBM | 0.83600 |
| Ratios and a prediction from the original dataset | 0.83532 |
| Logistic regression with splines | 0.83226 |

## Reproduce

You need [uv](https://docs.astral.sh/uv/), an authenticated Kaggle CLI, and to have accepted the competition rules. Run everything from this folder.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

kaggle competitions download playground-series-s6e12 -p data
unzip data/playground-series-s6e12.zip -d data
mkdir -p out

.venv/bin/python src/eda.py                 # exploration
.venv/bin/python src/cv.py lgbm 0 1 2 3 4   # LightGBM cross-validation
.venv/bin/python src/submit.py lgbm         # writes out/submission.csv
```

For the full blend:

1. Run `.venv/bin/python src/fe.py te 0 1 2 3 4`.
2. In `kernel/kernel-metadata.json`, replace the username in `id` with yours, then run `kaggle kernels push -p kernel --accelerator NvidiaTeslaT4`.
3. When it finishes, run `kaggle kernels output <your-username>/s6e12-xgb-t4 -p out/xgb`.
4. Run `.venv/bin/python src/submit.py lgbm fe_te xgb_d3 xgb_d5`.

The `orig` and `all` variants of `src/fe.py` also need the [original dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) in `data/original/`.

## Files

- `src/common.py`: data loading
- `src/cv.py`: LightGBM and logistic regression cross-validation
- `src/features.py`, `src/fe.py`: extra features and their evaluation
- `src/blend.py`: compares model blends
- `src/submit.py`: writes the submission file
- `kernel_lgbm/`: documented LightGBM notebook
- `kernel/`: XGBoost on a T4 GPU
