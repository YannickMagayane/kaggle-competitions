# Wide stack: plus stack and 31 more public models (no gain, not submitted)

Tests whether the 31 public CC0 models that goodpjw2008's "Part 4" notebook (public score 0.83956) stacks, and that
my bank did not hold yet, improve my best stack (`../kernel_stack_plus/`, CV 0.837765, public score 0.83883).

- goodpjw2008, [S6E12 attrition series artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts)
  (CC0): 26 models (generative transformers, LightGBM/XGBoost on per-value target encoding, RealMLP on tokens,
  GAM-start boosting, token transformer).
- Areeb Ali, [S6E12 screened GA2M token RealMLP OOF](https://www.kaggle.com/datasets/areebbb/s6e12-screened-ga2m-token-realmlp-oof)
  (CC0): 5 GAMs with different penalties.

Left out on purpose: Sofiya Maslennikova's 10-fold members (her 16 five-fold members are already in the bank) and
a bank whose licence is not stated.

## Checks

1. **Same file as the author's.** Each OOF file must match the AUC its author states, within 2e-5. All 31 pass.
2. **No near-copies.** 8 are dropped (|r| ≥ 0.9995 with a column already present), including the 5 GAMs (r = 1.00000).
3. **Penalty chosen on split 7** (300), scores reported on splits 42 and 43.
4. **Shuffle control.** The new columns shuffled across rows must not help.

## Results

| Split | Plus stack | Plus + 23 new models | Difference |
|---|---|---|---|
| 42 | 0.837765 | 0.837761 | −0.000004 |
| 43 | 0.837736 | 0.837733 | −0.000003 |
| 42, new columns shuffled (control) | 0.837765 | 0.837765 | −0.0000004 |

The new models carry no information the stack does not already have, so the script keeps the plus stack and the
submission is unchanged. **Not submitted.** The 0.83956 public score comes from a fixed rank blend with another
public submission (98 % weight), tuned on the public leaderboard; its own stack scores about the same as mine.

## Run

```bash
# replace the username in kernel-metadata.json with yours first; needs the outputs of my GPU kernels
kaggle kernels push -p kernel_stack_wide
```
