# Playground S6E12: Predicting Employee Attrition

[Competition page](https://www.kaggle.com/competitions/playground-series-s6e12). The goal is to predict the probability of `attrition`, scored with ROC AUC.

## Data

699,689 training rows, 299,867 test rows, 27 features, no missing values, 17.8% attrition.
The most useful features are `burnout_score`, `engagement_score` and `manager_support_score`.

I scanned both files with [iragi](https://pypi.org/project/iragi/) 0.6.4, a data quality package that I wrote (`src/quality.py`): 95.4/100 for train, 95.5/100 for test, no missing values and no duplicate rows. It also listed 17 drifted columns, which was a false alarm: this version compares the number of outliers, not their share, and train has 2.3 times more rows. A Kolmogorov-Smirnov test on the 20 numeric columns finds no significant drift (largest statistic 0.0027, smallest p-value 0.10).

## Results

| Model | 5-fold AUC | Public score |
|---|---|---|
| Best public file (0.84170, tuned on the public leaderboard) + 20 % my stack, rank blend | not measurable | **0.84160** |
| Same with 30 % my stack | not measurable | 0.84146 |
| **Plus stack with 9 newer generative models, two of them mine** | **0.837812** | **0.83890** |
| Strict stack plus 8 newer public models | 0.837765 | 0.83883 |
| Clean stack of 354 public models (other authors, see [Credits](#credits)) | 0.83776 | 0.83881 |
| Strict stack: 351 public models, 2 newer ones and my six GPU models | 0.83776 | 0.83881 |
| Stack of all 393 public models | 0.83789 (likely optimistic) | 0.83873 |
| Stack of my six GPU models (XGBoost, CatBoost, neural network, additive) | 0.83658 | not submitted |
| Blend of my LightGBM and XGBoost models | 0.83636 | 0.83762 |
| Additive model + shallow XGBoost | 0.83632 | not submitted |
| XGBoost, depth 5 | 0.83629 | not submitted |
| XGBoost, depth 3 | 0.83619 | not submitted |
| CatBoost | 0.83597 | not submitted |
| LightGBM | 0.83582 | 0.83723 |
| Additive model alone | 0.83577 | not submitted |
| Neural network | 0.83516 | not submitted |
| LightGBM with target encoding | 0.83487 | not submitted |

The stacks are ridge logistic regressions. The penalty was chosen on one split (seed 7) and the score measured on another (seed 42).

### Why the clean stack is better

The first stack used every model in the public bank. [Checks published by jinusun](https://www.kaggle.com/code/jinusun/s6e12-generative-tf-oof-stack-lb-0-83880) show that two groups inflate the validation score: models trained on 10 folds instead of the shared five, and one bank whose predictions appear to carry label information (strong evidence, not proof). I removed these 39 models. The validation score went down from 0.83789 to 0.83776, but the public score went up from 0.83873 to 0.83881. A gap that small may be noise, so the main benefit is a more honest estimate.

**Correction.** The clean stack still contained three GIRAFFE models that I should have removed: two trained on 10 folds, and one blend that includes 10-fold models. The strict stack drops them and adds two newer GIRAFFE models and my six GPU models. Validation is unchanged: 0.837760 against 0.837761.

My own models use the validation fold for early stopping, so their cross-validation scores may be slightly optimistic.

Kaggle notebooks: [From LightGBM to a Clean Stack](https://www.kaggle.com/code/yannickmagayane/s6e12-from-lightgbm-to-a-clean-stack) (full walkthrough) and [LightGBM baseline](https://www.kaggle.com/code/yannickmagayane/s6e12-lightgbm-cv-0-8358).

### Other experiments

Measured on the first fold only (LightGBM baseline: 0.83595).

| Experiment | AUC |
|---|---|
| Slower LightGBM | 0.83600 |
| Ratios and a prediction from the original dataset | 0.83532 |
| Logistic regression with splines | 0.83226 |

### Has the stack reached its limit?

Combining the same predictions differently did not help (clean stack: 0.837761).

| Experiment | 5-fold AUC |
|---|---|
| Clean stack plus my four GPU models | 0.837761 |
| Average of 16 stacks, each on a random half of the models | 0.837741 |
| That average plus the full stack | 0.837758 |
| Clean stack plus the additive models, learned weights | 0.837754 |
| Strict stack plus my three GenTF models (split 42; split 43: +0.000001, same as the shuffle control) | 0.837760 |
| Plus stack and 23 more public models from goodpjw2008's 0.83956 notebook (split 42; plus alone: 0.837765) | 0.837761 |

| Shallow trees on top of the final stack (final stack alone: 0.837812) | 0.837761 |
| Small neural network on top of the final stack | 0.837812 |

None of these was submitted.

## Next steps

The stack has reached its limit: recombining the same predictions changes the score by less than 1e-5 AUC. The remaining gains must come from models that are different from those already in the stack.

| Step | Why | Expected effect |
|---|---|---|
| Choose the number of trees inside the training folds | My own models stop early on the validation fold, so their scores are slightly optimistic | Honest scores and safer stack weights, small or no gain |
| ~~Train more generative models (GenTF) with new column orders~~ | Done on December 22: three variants, OOF 0.8350 to 0.8359 | No gain in the stack (`kernel_stack_gentf/`): 0.991 to 0.995 correlated with models already there |
| ~~Encode feature pairs~~ | goodpjw2008 measured no gain (0.836336 vs 0.836349) | Dropped |
| ~~Check the best public notebook (public score 0.83955)~~ | Done on December 22: its score comes from a rank blend tuned on the public leaderboard | Its 31 missing CC0 models add nothing (`kernel_stack_wide/`) |
| Pick two final submissions | The final ranking uses the private part of the test data | One honest stack chosen on cross-validation, one bolder version |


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

For the stack, replace the username in `kernel_stack_clean/kernel-metadata.json` with yours, then run `kaggle kernels push -p kernel_stack_clean`. It takes about 10 minutes on a CPU and writes `submission.csv`.

The `orig` and `all` variants of `src/fe.py` also need the [original dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) in `data/original/`.

## Files

Each folder has its own `README.md` with its role, measured scores and how to run it.

- `src/common.py`: data loading
- `src/cv.py`: LightGBM and logistic regression cross-validation
- `src/features.py`, `src/fe.py`: extra features and their evaluation
- `src/blend.py`: compares model blends
- `src/quality.py`: data quality report (needs `iragi==0.6.4`)
- `src/submit.py`: writes the submission file
- `kernel_lgbm/`: documented LightGBM notebook
- `kernel/`: XGBoost on a T4 GPU
- `kernel_nn/`: neural network and CatBoost on a T4 GPU
- `kernel_stack_final/`: best honest submission, plus stack and 9 newer generative models. CV 0.837812, public score 0.83890
- `kernel_gentf_semi/`: my semi-supervised generative transformer on a T4 GPU, OOF 0.83607 and 0.83549
- `kernel_stack_residual/`: trees and a neural network on top of the final stack; no gain, not submitted
- `kernel_stack_clean/`: earlier submission, with the author, source, license and weight of each model in `credits.csv`
- `kernel_stack_strict/`: strict stack, with the source and license of each public model in `credits.csv`
- `kernel_stack_plus/`: strict stack plus 8 public models released after the Super-Bank (next2060, noir1112, lucifer19), kept after four checks. CV 0.837765, public score 0.83883
- `kernel_stack/`: first version of the stack, kept for comparison
- `kernel_bag/`: averaged stacks, no gain
- `kernel_gentf/`: my generative transformer on a T4 GPU, three token orders, OOF 0.8350 to 0.8359
- `kernel_final_blend/`: bold final submission, best public file plus 20 % or 30 % of my stack (public 0.84160 and 0.84146)
- `kernel_stack_wide/`: plus stack and 31 public CC0 models from goodpjw2008 and Areeb Ali, with the same checks; no gain, not submitted
- `kernel_stack_gentf/`: strict stack plus GenTF, with near-copy, two-split and shuffle checks; no gain, not submitted
- `kernel_glm/`: one effect per value and per pair of features, then shallow XGBoost
- `kernel_guide/`: walkthrough notebook covering the whole project

## Credits

The final stack also uses the [fixed-order GPT-2](https://www.kaggle.com/datasets/vedant26s/s6e12-gpt2-fixed-order-oof) by vedant26s (CC BY 4.0) and six [GenTF models](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts) by goodpjw2008 (CC0).

The best submission combines predictions made by other Kaggle participants. I wrote the stacking code, not those models.

The strict stack also uses two models from the [GIRAFFE bank](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank) by superduperspacezebra (CC0).

The others come from the [S6E12 OOF Super-Bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) by Dariush Afshar (CC BY 4.0). Authors listed in the bank: abulrob, alex chilton, amanatar, aphoristicartist, areebbb, asteriospanoras, dariushafshar, dhananjayk2609, dimitriostsiakoulias, Emanuel Lazaro, Georgy Mamarin, georgymamarin, godofthunder2407, goodpjw2008, jinusun, masayakawamata, megayak, Mohammed Majeed, monya1, monya1 (Alen Sheriyazdanov), next2060, noir1112, qiuqiuh, ramprasadatluri, sametsssx, subodhdahal, superduperspacezebra, Vladimir Demidov (yekenot), zhurunda.
