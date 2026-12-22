# Generative transformer (GenTF)

A generative model of the rows: it learns `p(row | label)` and scores each row with Bayes' rule, so its predictions come from a different kind of model than the boosted trees in the stack.

- Each row becomes 39 tokens. A float gives two tokens (integer part, first decimal), `monthly_income` gives two (hundreds, last two digits), every other column gives one. Vocabulary: 801 tokens.
- A causal transformer (width 192, 4 layers, 6 heads) reads the label first, then predicts each token from the ones before it.
- Score = log p(row | yes) − log p(row | no) + log prior odds. The OOF and test files hold this logit.
- Same five folds as `src/cv.py`. A fixed 16 epochs and no early stopping, so no out-of-fold prediction is tuned on the fold it scores. Test predictions average the five fold models.
- Three token orders: the CSV's column order (`csv`), reversed (`rev`), and random orders (`random`).

The idea comes from jinusun's generative model for this competition, and the token scheme from next2060's description (Apache 2.0). This is my own implementation.

## Results

Run on a Kaggle T4 GPU (about 4 h 25 min for the three variants).

| Variant | Fold AUC (5 folds) | OOF AUC |
|---|---|---|
| `rev` | 0.83605, 0.83588, 0.83492, 0.83662, 0.83598 | 0.83588 |
| `random` | 0.83578, 0.83602, 0.83487, 0.83642, 0.83565 | 0.83574 |
| `csv` | 0.83494, 0.83553, 0.83419, 0.83600, 0.83446 | 0.83502 |

Added to the strict stack, the three variants bring no gain: see `../kernel_stack_gentf/`.

## Run

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_gentf
```

Outputs: `gentf_csv.npz`, `gentf_random.npz`, `gentf_rev.npz`, each with `oof` (train) and `pt` (test) logits. Set `SMOKE=1` for a one-epoch test run.
