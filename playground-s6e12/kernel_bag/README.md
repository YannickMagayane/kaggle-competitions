# Averaged stacks (no gain)

Averages 16 clean stacks, each fitted on a random half of the models, and adds my GPU models.

- Average alone: CV 0.837741. With the full stack: CV 0.837758. Clean stack: 0.837761.
- No gain, so it was not submitted. Kept to show that recombining the same predictions has reached its limit.

```bash
# replace the username in kernel-metadata.json with yours first
kaggle kernels push -p kernel_bag
```
