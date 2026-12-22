# Neural network and CatBoost on a T4 GPU

Kaggle notebook (`train_nn_cat.py`, private), same five folds as `src/cv.py`.

- Neural network: CV 0.83516.
- CatBoost: CV 0.83597.
- Writes `nn.npz` and `cat.npz`, reused by the strict stack. Neither was submitted on its own.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_nn
```
