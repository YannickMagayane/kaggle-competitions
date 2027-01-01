# Long Wait Club: sponsor the pets that wait the longest

**Subtitle:** A model finds the pets at risk of waiting over 100 days. Sponsors fund them first.

| At a glance | |
|:---|:---|
| **Live demo** | [longwait.rehoboth-services.org](https://longwait.rehoboth-services.org), no account needed |
| **Notebook** | [petfinder-adoption-risk](https://www.kaggle.com/code/yannickmagayane/petfinder-adoption-risk) |
| **Code** | [kaggle-competitions/petfinder-ai-fur-good/app](https://github.com/YannickMagayane/kaggle-competitions/tree/main/petfinder-ai-fur-good/app) |
| **Data** | 14,993 past listings |
| **Model** | AUC 0.754 in the app, 0.767 with photo analysis, 0.815 for the full blend |
| **Effect** | With money for 10 pets out of 100, our order reaches 6.4 that really wait. A random order, 2.7 |
| **Inference cost** | Zero: it runs in the browser |

## 1. The problem

In the PetFinder.my adoption data, 28% of 14,993 listings were still waiting after 100 days. Every extra week costs food and care, yet a general "Donate" button treats all pets alike.

Long Wait Club estimates which pets risk a long wait, puts them first, and asks for one concrete need: a month of food, a vaccine, a sterilisation.

## 2. What it does

| | Sponsors | Shelters and rescuers |
|:---|:---|:---|
| **See** | Pets ordered by risk, in plain words: "71 in 100 similar pets still wait after 100 days" | The risk of a pet, updated as they type |
| **Understand** | The main reasons, one need and its progress | What raises the risk, and what could help |
| **Do** | Give once or monthly, share the page of a pet | Sign up, publish a pet with real photos, send news, mark an adoption |
| **Come back** | Read the news of their pets. After an adoption, the site proposes the next one | See the risk fall as the listing improves |
| **Account** | Not needed | An email and a password, only to publish |

Companies sponsor a whole group with one gift, such as every pet without a vaccine. The highest risks are served first.

## 3. Data and model

The listings come from the PetFinder.my Adoption Prediction competition. The target is AdoptionSpeed 4: no adoption after 100 days.

### Validation

The same rescuer often posts many pets, so folds are grouped by rescuer. Every score is for rescuers that the model has never seen, like a new shelter.

| Model | AUC | Really waiting, among the 10% judged most at risk |
|:---|---:|---:|
| Rule on age only | 0.618 | 38% |
| Linear | 0.742 | 60% |
| **Small trees, used in the app** | **0.754** | **64%** |
| Same, with photo analysis | 0.767 | 66% |
| LightGBM, listing data only | 0.770 | 68% |
| LightGBM with photo and text vectors | 0.803 | 71% |
| Blend of all models | 0.815 | 73% |

The blend combines linear, LightGBM and CatBoost models with vectors from pretrained networks: DINOv2 and CLIP for photos, multilingual E5 for texts. Its weights are fitted on other rescuers than the ones they are scored on. It gains 0.045 AUC over LightGBM on listing data (95% interval 0.035 to 0.055, resampling whole rescuers).

### Calibration

People read these numbers, so they must mean what they say. In the blend's highest tenth, it predicts 76% and 73% really wait. In the lowest, 2% and 2%.

### Errors

Pets without a photo are the hardest.

| Group | Listings | Predicted | Really waiting | AUC |
|:---|---:|---:|---:|---:|
| Dogs | 8,132 | 30% | 30% | 0.816 |
| Cats | 6,861 | 26% | 26% | 0.813 |
| Under 4 months | 7,952 | 18% | 18% | 0.812 |
| Over 1 year | 2,782 | 39% | 40% | 0.793 |
| No photo | 341 | 67% | 62% | 0.728 |

### What the data shows

Pets with more photos wait less often:

| Photos in the listing | None | 1 | 2 to 3 | 4 to 5 | 6 or more |
|:---|---:|---:|---:|---:|---:|
| **Still waiting after 100 days** | 62% | 33% | 29% | 26% | 18% |

This is a link, not proof, and the site says so.

### What the order changes for the money

I drew 2,000 random sites of 100 pets, with money for 10, using only predictions for unseen rescuers.

| Order of the pets | Really waiting, among the 10 helped |
|:---|---:|
| Random | 2.7 |
| Oldest first | 3.7 |
| **Model in the app** | **6.4** |
| Blend | 7.2 |

This measures who gets the money, not how much people give.

## 4. From the notebook to the product

The app runs 200 small trees in the visitor's browser: 19 KB once compressed. They use only the answers of the form. Only different real words of the description count, so random or repeated letters change nothing. The trees are built so that more photos, more words, a name or a video can never raise the risk. The blend needs a GPU, so it is not in the app.

The server computes the risk again when a pet is saved, so nobody can send a false one. Forty shared examples check that the browser and the server agree to nine decimals. Every night, the app takes the latest model from the notebook, runs its tests, and goes online only if they pass.

### Photos

The ranking uses the form and the number of photos, so pets with and without photos are compared fairly. "Look at my photos" goes further: CLIP reads each photo in the browser, and a second set of trees, trained in the notebook, says which one to put first. It gains 0.014 AUC (95% interval 0.007 to 0.020).

### A reader that helps shelters write

Meaning did not help to predict the wait (+0.002 AUC), so the risk only counts words. A second model of ours reads them: "Help me write" shows which questions of families the text answers, what is missing, and behaviour or health problems to explain. It never changes the risk.

It runs in the browser, with no AI service: a public network (MiniLM, 23 MB) and nine small linear models. I trained it outside the notebook, on 502 sentences labelled one by one with an AI assistant; the script is in the code. On 170 other real sentences, its F1 is 0.77, against 0.67 for keywords. The keywords were chosen with the same assistant, so this is a first measure. It reads English only.

## 5. Who pays, and how money reaches the animals

Animal lovers, once or monthly, for a named pet and a named need. Companies, for a whole group.

A payment provider would collect the money for PetFinder.my or the shelter. Long Wait Club would never hold funds.

### What is real in the demo

| Part | Status |
|:---|:---|
| Model, scores and totals | Real, from the competition data |
| Risk of each pet | Computed by the model |
| Pets and shelter | Made up: the rules forbid republishing the listings |
| Payments | Simulated: no card is asked for, no money moves |

### Safeguards

| Risk | Protection |
|:---|:---|
| Robots | Limits per minute and a hidden field that only robots fill |
| Paying twice | A retry with the same key never counts twice |
| Giving to an adopted pet | Refused by the server |
| Fake listings | The team can suspend a shelter from a private page: its pets disappear at once |
| False risk values | The server ignores them and computes its own |

## 6. Cost and expected funds

Estimates run in the browser, so inference costs nothing. The whole site is one container that used about 71 MB of memory in production, so I assume a very small server at RM 25 a month. No paid API is used.

For 1,000 monthly active users, with an average gift of RM 25 a month:

| Share of users who sponsor | Funds a month | Hosting and inference | Left for animals |
|:---|---:|---:|---:|
| 0.5% | RM 125 | RM 25 | **RM 100** |
| 1% | RM 250 | RM 25 | **RM 225** |
| 2% | RM 500 | RM 25 | **RM 475** |

These shares and the average gift are assumptions, not measurements, and payment fees are not included. **One sponsor at RM 25 a month covers the hosting.**

## 7. Limits

| Limit | What it means | Next step |
|:---|:---|:---|
| Old data, one country | Habits may have changed | Retrain on recent listings |
| Links, not causes | The ideas are not promises | Test them with shelters |
| Effect on giving unknown | Showing the risk may not raise more | Compare this order with a random one |

## 8. Technology

Python, scikit-learn, LightGBM, CatBoost, PyTorch, Django, React, TypeScript and Docker. Code under the MIT license, documentation under CC BY 4.0.
