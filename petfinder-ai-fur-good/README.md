# PetFinder.my: AI Fur Good

[Hackathon page](https://www.kaggle.com/competitions/petfinder-ai-fur-good), until February 28, 2027. The goal is a working digital fundraising system for animal shelters, with real data science behind it.

## Idea

**Sponsor the pets that wait the longest.** A model estimates which pets risk staying without a home for more than 100 days. The app shows these pets first to sponsors, and explains why to the shelter.

The models of the app are small enough to run in the browser, so each prediction costs nothing.

## In short

- **Problem:** some pets wait for months, and donations rarely reach them first.
- **Data:** 14,993 listings of dogs and cats from PetFinder.my, with their photos, descriptions and adoption speed.
- **Model:** predicts the risk of waiting more than 100 days, from the facts, the photos and the text.
- **Result:** 73 % of the pets judged most at risk really wait, against 38 % with a rule on age.
- **Tools:** Python, LightGBM, CatBoost, scikit-learn, PyTorch, DINOv2, CLIP, multilingual E5.

## Status

| Part | State |
|---|---|
| Waiting-risk model (`kernel_risk/`) | done, AUC 0.815 |
| Web app with simulated payments (Django, React, Docker) | [online](https://longwait.rehoboth-services.org), code in [`app/`](app/) |
| Shelter accounts, real photos, private management page | done |
| Photo analysis in the browser (trained in the notebook) | done, AUC 0.767, advice only |
| Reader of descriptions in the browser ([`app/shared/text_model/`](app/shared/text_model/)) | done, F1 0.77 on 170 sentences |
| Nightly link from the notebook to the app | done |
| Video and writeup | [video](https://youtu.be/nWHQ203Xnks), [writeup](app/docs/writeup.md) |

## The model

`kernel_risk/risk.py` runs on Kaggle and uses the 14,993 listings of the earlier PetFinder.my Adoption Prediction competition:

- folds are grouped by rescuer, so the score holds for a shelter that the model has never seen;
- it is compared with two baselines: the same risk for every pet, and a simple rule on age;
- the full blend also uses the region, the second breed, how the description is written, and vectors from pretrained networks: DINOv2 and CLIP for the first four photos, multilingual E5 for the texts;
- LightGBM, CatBoost and linear models are blended, with weights fitted on other rescuers, and the gain is given with a 95 % interval;
- it reports the ranking quality, the calibration and the error of each group (dogs, cats, age, no photo);
- the app gets its own model, 200 small trees on the answers of its form, exported as JSON; a test checks that both give the same risk, and that a more complete listing never looks worse;
- a second set of small trees also reads the first photo, through CLIP, to advise which photo to put first.

28 % of the 14,993 listings were still waiting after 100 days. Scores on rescuers that the model has never seen:

| Model | AUC | Really waiting, among the 10 % judged most at risk |
|---|---|---|
| Rule on age only | 0.618 | 38 % |
| Linear | 0.742 | 60 % |
| Linear with the words of the description | 0.751 | 63 % |
| **Small trees, used in the app** | **0.754** | **64 %** |
| The same, with photo analysis | 0.767 | 66 % |
| LightGBM, listing data only | 0.770 | 68 % |
| Photo and text vectors only | 0.767 | 66 % |
| LightGBM with photo and text vectors | 0.803 | 71 % |
| **Blend of all models** | **0.815** | **73 %** |

- The blend gains 0.045 over LightGBM on listing data (95 % interval: 0.035 to 0.055).
- Photo analysis gains 0.014 in the app (95 % interval: 0.007 to 0.020). It only advises which photo to put first.
- The predicted risks are close to the real rates: 76 % predicted and 73 % real in the highest tenth, 2 % and 2 % in the lowest.
- The weakest group is pets without a photo: 341 listings, AUC 0.728.
- Tried and left out: support vector and neural networks on the same vectors. They add 0.001 or less to the blend.

What the order of the pets changes for the money, on random sites of 100 pets with money for 10 (out-of-fold risks):

| Order | Pets that really wait, among the 10 helped |
|---|---|
| Random | 2.7 |
| Oldest first | 3.7 |
| **Model of the app** | **6.4** |
| Blend | 7.2 |

The notebook also exports totals, without any listing (`facts.json`). Share of pets still waiting after 100 days:

| Photos in the listing | None | 1 | 2 to 3 | 4 to 5 | 6 or more |
|---|---|---|---|---|---|
| Still waiting | 62 % | 33 % | 29 % | 26 % | 18 % |

These totals show what goes together, not what causes it.

`kernel_risk/metrics.json` holds every score, and `kernel_risk/model.json` the small trees of the app, which answer instantly in the browser. The blend needs real photos and a GPU.

```bash
# put your Kaggle username in kernel_risk/kernel-metadata.json first
kaggle kernels push -p kernel_risk --accelerator NvidiaTeslaT4

# tests, on made-up listings (from this folder)
pip install -r ../requirements-dev.txt
python -m pytest -q tests
```

## The reader of descriptions

It is trained outside the Kaggle notebook, by `app/shared/text_model/train.py`. It tells a shelter which questions of families a text answers, and points at behaviour or health problems. It never changes the risk.

On 170 real sentences kept for the test, its F1 is 0.77, against 0.67 for a search of keywords. The sentences were labelled with an AI assistant, which also helped to choose the keywords: this is a first measure. It reads English only and can be wrong: "He doesn't bite" may raise an alert.

## Data and license

The code is under the repository's [MIT license](../LICENSE). The competition data is for non-commercial use only and is not included.
