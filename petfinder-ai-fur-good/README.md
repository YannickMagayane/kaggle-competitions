# PetFinder.my: AI Fur Good

[Hackathon page](https://www.kaggle.com/competitions/petfinder-ai-fur-good), until February 28, 2027. The goal is a working digital fundraising system for animal shelters, with real data science behind it.

## Idea

**Sponsor the pets that wait the longest.** A model estimates which pets risk staying without a home for more than 100 days. The app shows these pets first to sponsors, and explains why to the shelter.

The model is meant to be small enough to run in the browser, so each prediction costs nothing.

## Status

| Part | State |
|---|---|
| Waiting-risk model (`kernel_risk/`) | first version done, AUC 0.758 |
| Web app with simulated payments | to do |
| Live demo, video and writeup | to do |

## The model

`kernel_risk/risk.py` runs on Kaggle and uses the 14,993 listings of the earlier PetFinder.my Adoption Prediction competition:

- folds are grouped by rescuer, so the score holds for a shelter that the model has never seen;
- it is compared with two baselines: the same risk for every pet, and a simple rule on age;
- version 2 adds the region, the second breed, how the description is written, and vectors from pretrained networks: DINOv2 and CLIP for the first four photos, multilingual E5 for the texts;
- LightGBM, CatBoost and linear models are blended, with weights fitted on other rescuers, and the gain is given with a 95 % interval;
- it reports the ranking quality, the calibration and the error of each group (dogs, cats, age, no photo);
- the linear version is exported as JSON for the app, and a test checks that both give the same risk.

28 % of the 14,993 listings were still waiting after 100 days. Scores on rescuers that the model has never seen:

| Model | AUC | Really waiting, among the 10 % judged most at risk |
|---|---|---|
| Rule on age only | 0.618 | 38 % |
| Linear, small enough for the browser | 0.717 | 58 % |
| Linear with the words of the description | 0.728 | 61 % |
| LightGBM | 0.751 | 64 % |
| **Mean of LightGBM and linear with text** | **0.758** | **66 %** |

The predicted risks are close to the real rates: 63 % predicted and 66 % real in the highest tenth, 7 % and 5 % in the lowest. The weakest group is pets without a photo (341 listings, AUC 0.647). `kernel_risk/metrics.json` holds every score, and `kernel_risk/model.json` the linear model for the app.

```bash
# put your Kaggle username in kernel_risk/kernel-metadata.json first
kaggle kernels push -p kernel_risk --accelerator NvidiaTeslaT4

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```

## Data and license

The code is under the repository's [MIT license](../LICENSE). The competition data is for non-commercial use only and is not included.
