# Plus stack with the newest models (best honest submission)

Adds to the plus stack (`../kernel_stack_plus/`) the five-fold models published since, and my own GenTF-SS (`../kernel_gentf_semi/`). 10-fold models are left out. 57 columns were tested; 48 were near-copies of models already in the stack and were dropped. The 9 others were kept: my two GenTF-SS, six GenTF from goodpjw2008 (CC0) and the fixed-order GPT-2 from vedant26s (CC BY 4.0).

## Results (December 31)

| Check | Plus stack | With the 9 new models |
|---|---|---|
| CV, split 42 | 0.837765 | **0.837812** |
| CV, split 43 | 0.837736 | 0.837782 |
| CV, split 42, new rows shuffled | | 0.837759 |
| Public score | 0.83883 | **0.83890** |

| Added alone to the plus stack | CV, split 42 |
|---|---|
| GPT-2 (vedant26s) | 0.837807 |
| My two GenTF-SS | 0.837773 |
| Six GenTF (goodpjw2008) | 0.837764 |

Most of the gain comes from the GPT-2. It is small, but it holds on both splits and disappears when the new rows are shuffled.

`credits.csv` lists the source and license of every model.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_stack_final
```
