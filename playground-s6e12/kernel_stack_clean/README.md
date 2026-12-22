# Clean stack

Same stack without the 39 models that may inflate the CV: 10-fold models and Aman Atar's bank, following [checks published by jinusun](https://www.kaggle.com/code/jinusun/s6e12-generative-tf-oof-stack-lb-0-83880).

- 354 public models: CV 0.83776, **public score 0.83881**.
- The penalty is chosen on one split (seed 7) and the score measured on another (seed 42).
- `credits.csv` gives the author, source, license and weight of each model. It takes about 10 minutes on a Kaggle CPU.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_stack_clean
```
