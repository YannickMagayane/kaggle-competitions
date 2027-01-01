# PetFinder.my: AI Fur Good

[Hackathon page](https://www.kaggle.com/competitions/petfinder-ai-fur-good), until February 28, 2027. The goal is a working digital fundraising system for animal shelters, with real data science behind it.

## Idea

**Sponsor the pets that wait the longest.** A model estimates which pets risk staying without a home for more than 100 days. The app shows these pets first to sponsors, and explains why to the shelter.

The model is meant to be small enough to run in the browser, so each prediction costs nothing.

## Status

| Part | State |
|---|---|
| Waiting-risk model (`kernel_risk/`) | first run in progress |
| Web app with simulated payments | to do |
| Live demo, video and writeup | to do |

## The model

`kernel_risk/risk.py` runs on Kaggle and uses the 14,993 listings of the earlier PetFinder.my Adoption Prediction competition:

- folds are grouped by rescuer, so the score holds for a shelter that the model has never seen;
- it is compared with two baselines: the same risk for every pet, and a simple rule on age;
- it reports the ranking quality, the calibration and the error of each group (dogs, cats, age, no photo);
- the linear version is exported as JSON for the app, and a test checks that both give the same risk.

Scores are added here once measured.

```bash
# put your Kaggle username in kernel_risk/kernel-metadata.json first
kaggle kernels push -p kernel_risk

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```

## Data and license

The code is under the repository's [MIT license](../LICENSE). The competition data is for non-commercial use only and is not included.
