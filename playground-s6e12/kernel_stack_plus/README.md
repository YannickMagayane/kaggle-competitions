# Strict stack plus newer public models

Tests 11 public models released after the Super-Bank on top of the strict stack:

- next2060: three generative models (GenTF, GPT-2), GLMBoost and RealMLP (Apache 2.0);
- yekenot: a newer RealMLP (Apache 2.0);
- noir1112: four small models (CC BY 4.0), without its level-2 stack;
- lucifer19: a DeepFM (CC0).

A model is kept only if it uses the same five folds, is not a near-copy of a model already in the stack, improves the CV on two splits (seeds 42 and 43), and loses that gain when its rows are shuffled.

## Results (December 22)

- All candidates use the shared five folds.
- Three were near-copies of models already in the stack and were dropped: next2060's RealMLP and GLMBoost, and yekenot's newer RealMLP.
- The 8 others were kept: next2060's GenTF (two versions) and GPT-2, noir1112's four models, lucifer19's DeepFM.

| Check | Without the new models | With them |
|---|---|---|
| CV, split 42 | 0.837760 | 0.837765 |
| CV, split 43 | 0.837728 | 0.837736 |
| CV, split 42, new rows shuffled | | 0.837758 |
| Public score | 0.83881 | **0.83883** |

The gain holds on both splits and disappears when the new columns are shuffled, so it is real, but it is tiny (under 1e-5 AUC in CV). The fold-to-fold spread is about 0.0015, so the public score gain of 0.00002 may be noise.

`credits.csv` lists the source and license of every model.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_stack_plus
```
