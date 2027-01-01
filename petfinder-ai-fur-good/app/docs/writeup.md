# Long Wait Club: sponsor the pets that wait the longest

**Subtitle:** A model finds the pets at risk of waiting over 100 days. Sponsors fund them first.

| At a glance | |
|:---|:---|
| **Live demo** | [longwait.rehoboth-services.org](https://longwait.rehoboth-services.org), no account needed |
| **Notebook** | [petfinder-adoption-risk](https://www.kaggle.com/code/yannickmagayane/petfinder-adoption-risk) |
| **Code** | [kaggle-competitions/petfinder-ai-fur-good/app](https://github.com/YannickMagayane/kaggle-competitions/tree/main/petfinder-ai-fur-good/app) |
| **Data** | 14,993 past listings |
| **Model** | AUC 0.754 in the app, 0.801 for the full blend |
| **Effect** | With money for 10 pets out of 100, our order reaches 6.4 that really wait. A random order, 2.7 |
| **Inference cost** | Zero: it runs in the browser |

## 1. The problem

In the PetFinder.my adoption data, 28% of 14,993 listings were still waiting after 100 days. Every extra week costs food and care. Yet a general "Donate" button treats all pets alike, and the ones that wait longest are the easiest to overlook.

Long Wait Club turns that wait into a reason to give. It estimates which pets risk a long wait, puts them first, and asks for one concrete need: a month of food, a vaccine, a sterilisation.

## 2. What it does

| | Sponsors | Shelters and rescuers |
|:---|:---|:---|
| **See** | Pets ordered by risk, in plain words: "71 in 100 similar pets still wait after 100 days" | The risk of a pet, updated as they type |
| **Understand** | The main reasons, one need and its progress | What raises the risk, and what could help |
| **Do** | Give once or monthly, share the page of a pet | Publish the card, send news, mark an adoption |
| **Come back** | Read the news of their pets. After an adoption, the site proposes the next one | See the risk fall as the listing improves |
| **Account** | Not needed | Only to publish, which keeps fake listings out |

Companies sponsor a whole group with one gift, such as every pet without a vaccine. The highest risks are served first, and nothing is charged beyond what is missing. On phones, the site is laid out like an app.

## 3. Data and model

I used the 14,993 listings of the PetFinder.my Adoption Prediction competition. The target is AdoptionSpeed 4: no adoption after 100 days.

### Validation

The same rescuer often posts many pets, so folds are grouped by rescuer. Every score is for rescuers that the model has never seen, which is the situation of a new shelter joining the site.

| Model | AUC | Really waiting, among the 10% judged most at risk |
|:---|---:|---:|
| Rule on age only | 0.618 | 38% |
| Linear | 0.717 | 58% |
| **Small trees, used in the app** | **0.754** | **64%** |
| LightGBM, without photos | 0.758 | 67% |
| LightGBM with photo and text vectors | 0.789 | 70% |
| Blend of all models | 0.801 | 73% |

The blend combines linear, LightGBM and CatBoost models with vectors from pretrained networks: DINOv2 and CLIP for photos, multilingual E5 for texts. Its weights are fitted on other rescuers than the ones they are scored on. It gains 0.043 AUC over LightGBM without photos (95% interval 0.034 to 0.050, resampling whole rescuers).

### Calibration

People read these numbers, so they must mean what they say. In the blend's highest tenth, it predicts 74% and 73% really wait. In the lowest, 3% and 2%.

### Errors

The blend is weakest for pets without a photo.

| Group | Listings | Predicted | Really waiting | AUC |
|:---|---:|---:|---:|---:|
| Dogs | 8,132 | 30% | 30% | 0.807 |
| Cats | 6,861 | 25% | 26% | 0.792 |
| Under 4 months | 7,952 | 18% | 18% | 0.783 |
| Over 1 year | 2,782 | 39% | 40% | 0.798 |
| No photo | 341 | 66% | 62% | 0.685 |

### What the data shows

Pets with more photos wait less often:

| Photos in the listing | None | 1 | 2 to 3 | 4 to 5 | 6 or more |
|:---|---:|---:|---:|---:|---:|
| **Still waiting after 100 days** | 62% | 33% | 29% | 26% | 18% |

This is a link, not proof that photos cause adoptions, and the site says so.

### What the order changes for the money

I drew 2,000 random sites of 100 pets, with money for 10, using only predictions for unseen rescuers.

| Order of the pets | Really waiting, among the 10 helped |
|:---|---:|
| Random | 2.7 |
| Oldest first | 3.7 |
| **Model in the app** | **6.4** |
| Blend | 7.1 |

This measures who gets the money, not whether people give more.

## 4. From the notebook to the product

The app runs 200 small trees in the visitor's browser: 19 KB once compressed. They use only the answers of the form. Adding the breed to it moved the AUC from 0.717 to 0.753, more than any tuning did. Only different real words of the description count, so random or repeated letters change nothing. This kept the score and closed an easy way to cheat. The bar also shows where the risk was before the last answer, and what past listings say about it. The trees are built so that more photos, more words, a name or a video can never raise the risk. The blend needs real photos and a GPU: it shows what a nightly ranking could add, and is not in the app.

The server computes the risk again when a pet is saved, so nobody can send a false one. Forty shared examples check that the browser and the server agree to nine decimals. Every night, the app takes the latest model from the notebook, runs its tests, and goes online only if they pass.

## 5. Who pays, and how money reaches the animals

### Who pays

Animal lovers, once or monthly, for a named pet and a named need. Companies, for a whole group.

### How it arrives

In production, a payment provider would collect the money for PetFinder.my or the shelter, which would pay for the need shown. Long Wait Club would never hold funds.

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
| Fake listings | Only shelter accounts can publish |
| False risk values | The server ignores them and computes its own |

## 6. Cost and expected funds

Estimates run in the browser, so inference costs nothing. The whole site is one container that used about 71 MB of memory in production. That fits on a very small server, for which I assume RM 25 a month. No paid API is used.

For 1,000 monthly active users, with an average gift of RM 25 a month:

| Share of users who sponsor | Funds a month | Hosting and inference | Left for animals |
|:---|---:|---:|---:|
| 0.5% | RM 125 | RM 25 | **RM 100** |
| 1% | RM 250 | RM 25 | **RM 225** |
| 2% | RM 500 | RM 25 | **RM 475** |

These shares and the average gift are assumptions, not measurements, and payment fees are not included. **One sponsor at RM 25 a month covers the hosting.** A trial with a few shelters would replace the assumptions with real numbers.

## 7. Limits

| Limit | What it means | Next step |
|:---|:---|:---|
| Old data, one country | Habits may have changed | Retrain on recent listings |
| Links, not causes | The ideas are not promises | Test them with shelters |
| Effect on giving unknown | Showing the risk may not raise more | Compare this order with a random one |
| Low estimates | They could hide a pet that also needs help | Keep every pet visible, as today |
| Small demo setup | One process, small database | PostgreSQL and a payment provider |

## 8. Technology

Python, scikit-learn, LightGBM, CatBoost, PyTorch, Django, React, TypeScript and Docker. Code under the MIT license, documentation under CC BY 4.0.
