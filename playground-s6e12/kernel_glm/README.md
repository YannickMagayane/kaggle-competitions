# Additive model, then shallow XGBoost

Kaggle notebook (`glm_boost.py`, private).

1. An additive model learns one effect per value and per binned pair of features.
2. Shallow XGBoost starts from its logit and corrects what it missed.

The logit given to the trees for a training row always comes from a model that did not see that row (five inner folds).

- Additive model alone: CV 0.83577.
- With XGBoost: CV 0.83632, my best single model.
- Writes `glm.npz` and `glm_boost.npz`, reused by the strict stack.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_glm
```
