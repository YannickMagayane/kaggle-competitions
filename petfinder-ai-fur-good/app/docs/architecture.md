# Architecture

```
Kaggle notebook ──(model, scores, totals, every night)──> shared/*.json
                                                              │
                         ┌────────────────────────────────────┤
                         ▼                                    ▼
              frontend (React, browser)            backend (Django, server)
              instant estimate, ideas    ──API──>  saved risk, payments, accounts ──> SQLite
```

One Docker container serves both the built interface (WhiteNoise) and the API (Gunicorn). Traefik adds HTTPS in front of it.

## Folders

| Path | Role |
|---|---|
| `backend/config/` | Django settings, addresses, server entry point |
| `backend/pets/models.py` | Shelter, pet and sponsorship tables. Saving a pet computes its risk |
| `backend/pets/risk.py` | The model on the server |
| `backend/pets/serializers.py` | Checks on what the API receives |
| `backend/pets/views.py` | The API |
| `backend/pets/groups.py` | Groups for companies, and how their money is shared out |
| `backend/pets/pages.py` | The interface's page, with the preview of a shared link |
| `backend/pets/management/commands/` | `seed_demo`: made-up pets. `refresh_risks`: computes saved risks again |
| `frontend/src/risk.ts` | The model in the browser, the reasons and the ideas |
| `frontend/src/api.ts` | Calls to the API, with readable error messages |
| `frontend/src/Home.tsx`, `SponsorDialog.tsx` | Page for sponsors |
| `frontend/src/LiveRisk.tsx` | The bar: the risk, its last move and the figures of the notebook |
| `frontend/src/ShelterSpace.tsx`, `MyListings.tsx` | Page for shelters: estimate, listings, news |
| `frontend/src/PetPage.tsx`, `MyPets.tsx`, `Companies.tsx` | Shared page of a pet, news for a sponsor, gifts of companies |
| `tools/share_images.py` | Draws the images of `frontend/public/share/` |
| `frontend/src/PetCard.tsx`, `Portrait.tsx` | A pet as sponsors see it, drawn from its facts |
| `frontend/src/Facts.tsx` | Charts of the data totals |
| `shared/` | Model, scores, totals, and examples that both sides must score the same way |

## Choices

- **The risk is computed twice.** The browser answers while the shelter types and costs nothing. The server computes its own value when a pet is saved, so nobody can send a false one. `shared/risk_cases.json` holds 40 examples that the tests of both sides must match to 9 decimals.
- **A small model in the app.** The app runs 200 small trees on the answers of its form: 68 KB with the word list, 19 KB once compressed, AUC 0.754. More photos, more words, a name or a video can never raise the risk. The full blend (AUC 0.801) needs real photos and a GPU, and the demo pets have no photo.
- **Ideas are comparisons.** "What could help" is the estimate for the same listing with one change. It reflects past listings and does not prove a cause, and the page says so.
- **Payments are simulated.** The browser sends a key with each payment. Sending the same key again returns the first payment, so a retry never counts twice.
- **One server process.** The limits on payments and sign-ins are counted in memory. With several processes, they would need a shared cache such as Redis.
- **Only real words count.** The model counts the different words of a description that many rescuers use (`words` in `shared/risk_model.json`). Repeated or random letters change nothing. Texts in other alphabets count as no words.
- **No account for sponsors.** The random key of a payment opens its news. The browser keeps it, and a private link carries it after `#`, a part that browsers never send to a server.
- **The model decides where the money goes.** Companies pay for a group, and the highest risks are served first. The notebook measures what this order changes (`money` in `shared/facts.json`).
- **SQLite.** Enough for a demo with one process, with nothing else to run. Move to PostgreSQL before real use.
- **No listing from the competition.** Its rules forbid sharing the data, so the pets are made up and only totals are shown.

## From the notebook to the site

1. `petfinder-adoption-risk` on Kaggle writes `model.json`, `metrics.json` and `facts.json`.
2. `shared/sync_model.py` downloads them, checks that the model uses the inputs the app computes, and writes `shared/`.
3. On the live site, a private workflow does this every night, runs the tests, and continues only if something changed.
4. It then builds the image and sends it to the server. Those deployment files are not in this public copy.
5. At start, `refresh_risks` computes the saved risks with the new model.

To add an input to the model, change `features` in the notebook, `inputs` in `backend/pets/risk.py` and `inputs` in `frontend/src/risk.ts`. Until all three agree, step 2 stops and the site keeps its current model.
