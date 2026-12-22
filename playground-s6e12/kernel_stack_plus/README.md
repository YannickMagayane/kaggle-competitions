# Strict stack plus newer public models (in progress)

Tests 11 public models released after the Super-Bank on top of the strict stack:

- next2060: three generative models (GenTF, GPT-2), GLMBoost and RealMLP (Apache 2.0);
- yekenot: a newer RealMLP (Apache 2.0);
- noir1112: four small models (CC BY 4.0), without its level-2 stack;
- lucifer19: a DeepFM (CC0).

A model is kept only if it uses the same five folds, is not a near-copy of a model already in the stack, improves the CV on two splits (seeds 42 and 43), and loses that gain when its rows are shuffled.

Results pending.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_stack_plus
```
