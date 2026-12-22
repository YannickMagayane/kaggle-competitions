# First stack (kept for comparison)

Ridge logistic regression on all 393 models of the [S6E12 OOF Super-Bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) by Dariush Afshar (CC BY 4.0).

- CV 0.83789, public score 0.83873.
- The CV is likely optimistic: some members were trained on 10 folds, and one bank seems to carry label information. `kernel_stack_clean` fixes this.
- `credits.csv` lists the author, source and license of every model.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_stack
```
