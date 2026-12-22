# Strict stack

The clean stack still held three GIRAFFE models tied to 10-fold training. This version removes them and adds:

- two newer GIRAFFE models by superduperspacezebra (CC0);
- my six GPU models from `kernel`, `kernel_nn` and `kernel_glm`.

CV 0.83776 (unchanged), public score 0.83881. `credits.csv` lists the source and license of each public model.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_stack_strict
```
