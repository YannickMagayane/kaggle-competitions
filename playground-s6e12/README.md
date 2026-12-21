# Playground S6E12: Predicting Employee Attrition

[Competition page](https://www.kaggle.com/competitions/playground-series-s6e12). The goal is to predict the probability of `attrition`, scored with ROC AUC.

## Data

699,689 training rows, 299,867 test rows, 27 features, no missing values, 17.8% attrition.
The most useful features are `burnout_score`, `engagement_score` and `manager_support_score`.

## Results

| Model | 5-fold AUC | Public score |
|---|---|---|
| **Stack of 393 public models** (other authors, see [Credits](#credits)) | **0.83789** | **0.83873** |
| Blend of my four models below | 0.83636 | 0.83762 |
| XGBoost, depth 5 | 0.83629 | not submitted |
| XGBoost, depth 3 | 0.83619 | not submitted |
| LightGBM | 0.83582 | 0.83723 |
| LightGBM with target encoding | 0.83487 | not submitted |

The stack is a ridge logistic regression. Its penalty was chosen on one split (seed 7) and its score measured on another (seed 42).

My four models use the validation fold for early stopping, so their cross-validation scores may be slightly optimistic.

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

For the stack, replace the username in `kernel_stack/kernel-metadata.json` with yours, then run `kaggle kernels push -p kernel_stack`. It takes about 10 minutes on a CPU and writes `submission.csv`.

The `orig` and `all` variants of `src/fe.py` also need the [original dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) in `data/original/`.

## Files

- `src/common.py`: data loading
- `src/cv.py`: LightGBM and logistic regression cross-validation
- `src/features.py`, `src/fe.py`: extra features and their evaluation
- `src/blend.py`: compares model blends
- `src/submit.py`: writes the submission file
- `kernel_lgbm/`: documented LightGBM notebook
- `kernel/`: XGBoost on a T4 GPU
- `kernel_stack/`: stack of public models, with the author, source, license and weight of each one in `credits.csv`

## Credits

The best submission combines predictions made by other Kaggle participants. I wrote the stacking code, not those models.

They come from the [S6E12 OOF Super-Bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) by Dariush Afshar (CC BY 4.0). Authors listed in the bank: abulrob, alex chilton, amanatar, aphoristicartist, areebbb, asteriospanoras, dariushafshar, dhananjayk2609, dimitriostsiakoulias, Emanuel Lazaro, Georgy Mamarin, georgymamarin, godofthunder2407, goodpjw2008, jinusun, masayakawamata, megayak, Mohammed Majeed, monya1, monya1 (Alen Sheriyazdanov), next2060, noir1112, qiuqiuh, ramprasadatluri, sametsssx, subodhdahal, superduperspacezebra, Vladimir Demidov (yekenot), zhurunda.
