# Strict stack plus GenTF (no gain, not submitted)

Tests whether my three generative-transformer models (`../kernel_gentf/`) improve the strict stack (`../kernel_stack_strict/`).

## Checks

1. **No near-copies.** Each GenTF column must have |r| < 0.9995 with every other column. Highest values: `csv` 0.99071, `rev` 0.99355, `random` 0.99521. All three pass.
2. **Penalty chosen on one split, scores reported on two others.** The L2 penalty is picked on split 7 (300), then the stack is scored on splits 42 and 43 with and without GenTF.
3. **Shuffle control.** The GenTF columns are shuffled across rows, which keeps their values but breaks the link to the rows. A real gain must beat this control.

## Results

| Split | Strict stack | With GenTF | Difference |
|---|---|---|---|
| 42 | 0.837760 | 0.837760 | 0.000000 |
| 43 | 0.837728 | 0.837729 | +0.000001 |
| 42, GenTF shuffled (control) | 0.837760 | 0.837760 | −0.000001 |

Weights given to the GenTF columns on the full data: `csv` 0.0134, `random` −0.0077, `rev` 0.0676.

The difference is the same size as the shuffle control, so it is noise. The GenTF predictions are 0.991 to 0.995 correlated with models already in the stack (most likely the public generative models), so they add nothing new. **Not submitted**: the best score stays at CV 0.837765, public score 0.83883 (`../kernel_stack_plus/`).

## Run

```bash
# replace the username in kernel-metadata.json with yours first; needs the outputs of kernel_gentf
kaggle kernels push -p kernel_stack_gentf
```

`credits.csv` lists the source and license of each public model, as in the strict stack.
