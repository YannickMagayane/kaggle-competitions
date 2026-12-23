# Bold final submission: best public file plus my stack

The public leaderboard jumped to 0.8417 on December 23. The top files are chains of about fifteen blending steps
between public submissions, each dose tuned on the public leaderboard, with no out-of-fold predictions behind
them. Their own honest stacks score about the same as mine in cross-validation (goodpjw2008: 0.837787, mine:
0.837765).

This folder builds the second, bolder of my two final submissions: goodpjw2008's public 0.84170 file
([notebook](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-84170), Apache 2.0,
pinned by SHA-256) moved toward my own stack (`../kernel_stack_plus/`) on the rank scale:

`z = (1 − w) · Φ⁻¹(rank_public) + w · Φ⁻¹(rank_mine)`, then `Φ(z)`.

My stack is an independent pipeline (Spearman 0.9904 with the public file), so it adds a view the public chain
does not have. The weight is fixed in advance; no out-of-fold data exists to choose it.

## Results

| File | Public score |
|---|---|
| goodpjw2008's public file alone (not mine, not submitted by me) | 0.84170 (stated by the author) |
| Public file + 20 % my stack | **0.84160** |
| Public file + 30 % my stack | 0.84146 |
| My plus stack alone | 0.83883 |

The public score drops a little as my share grows, as expected: the public file is tuned on the public part of the
test data. The final ranking uses the private part, where those tuned doses may not hold. The two final picks
are my plus stack (safe) and the 20 % blend (bold).

## Run

```bash
python blend.py PATH/TO/public_submission.csv PATH/TO/plus_submission.csv out/
```
