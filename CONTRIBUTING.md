# Contributing

1. Open an issue describing your idea or the problem you found.
2. Create a branch, then open a small, focused pull request.
3. Report the score **before and after**, measured on the same folds.

## Rules

- Never add competition data, Kaggle tokens or secret files.
- Compute any encoding that uses the target inside the training fold only.
- Report experiments that did not help too: it saves others from repeating them.
- Follow each competition's rules, especially on code sharing.

## Commit messages

Name the competition, the model and the scores: `feat(s6e12): LightGBM, CV 0.83582, LB 0.83723`.
