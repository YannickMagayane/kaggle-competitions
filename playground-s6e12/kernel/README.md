# XGBoost on a T4 GPU

Kaggle notebook (`train_xgb.py`, private) that trains XGBoost at depth 3 and depth 5 on the same five folds as `src/cv.py`.

- Depth 3: CV 0.83619. Depth 5: CV 0.83629.
- Blended with my two LightGBM models: CV 0.83636, public score 0.83762.
- Writes `xgb_d3.npz` and `xgb_d5.npz` (out-of-fold and test predictions), reused by the strict stack.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel
```
Add `--accelerator NvidiaTeslaT4` for the GPU, then download the outputs with `kaggle kernels output <username>/s6e12-xgb-t4 -p out/xgb`.
