# Long Wait Club

Sponsor the shelter pets that risk waiting the longest for a home. Entry for the [PetFinder.my: AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon. [Live demo](https://longwait.rehoboth-services.org), [video](https://youtu.be/nWHQ203Xnks).

![Pets ordered by risk](docs/media/1-pets.png)

- **Home:** pets ordered by their risk of waiting more than 100 days, with the reasons and a simulated sponsorship.
- **Page of each pet:** made to be shared on WhatsApp and Facebook, with its picture and its need.
- **Your pets:** news for sponsors, without an account. When a pet is adopted or funded, the site proposes the next one.
- **Companies:** one gift for a whole group, highest risk first.
- **For shelters:** describe a pet and see its risk, what raises it and what could help. The estimate runs in the browser.
- **Help me write:** a small model reads the description and shows what families will find in it, and what is missing.
- **Look at my photos:** a second model says which photo to put first. Neither texts nor photos are sent for these two.
- **Accounts:** a shelter signs up with an e-mail, then publishes its pets with up to five photos.
- **Management page:** for the team only, to suspend or restore a shelter and remove a photo.

| Reading the description | Choosing the first photo |
|---|---|
| ![The reader shows the questions that the text answers](docs/media/5-shelter.png) | ![The risk with each photo first](docs/media/7-photos.png) |

## Documentation

- [Architecture](docs/architecture.md): folders, choices, and the way from the notebook to the site.
- [API](docs/api.md): addresses, fields and errors.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Node 22 or later.

```bash
DEMO_SHELTER_PASSWORD=choose-one ./run.sh   # then open http://127.0.0.1:5173
```

The password is set the first time only, for the account `demo-shelter`.

## Run it with Docker

```bash
DEMO_SHELTER_PASSWORD=choose-one docker compose up --build -d   # then open http://127.0.0.1:8080
docker compose down                                             # stop; the data stays in the volume
```

To create a manager: `docker compose exec app python manage.py createsuperuser`.

One container serves the API and the interface. To put it online, run it behind an HTTPS proxy that sets `X-Forwarded-Proto`, without `DJANGO_HTTPS: "0"`, with `DJANGO_ALLOWED_HOSTS` set to the domain.

## Connection to the Kaggle notebook

[The notebook](https://www.kaggle.com/code/yannickmagayane/petfinder-adoption-risk) trains the models and exports `model.json` and `metrics.json`. Every night, the live site takes its latest version, if the tests pass. To do the same here:

```bash
python shared/sync_model.py
```

The app uses 200 small trees on the answers of its form (AUC 0.754), which run in the browser for free. Photo analysis, also in the browser, reaches 0.767 and only gives advice. The full blend (AUC 0.815) needs a GPU: it is not in the app.

On first use, the browser loads a public network from Hugging Face (23 MB for texts, 89 MB for photos) and its engine from jsDelivr, then keeps them.

`backend/pets/risk.py` and `frontend/src/risk.ts` hold the same computation, and `shared/risk_cases.json` checks that they agree. Saved risks are computed again at each start.

`shared/facts.json` holds totals computed by the notebook on the 14,993 past listings. The listings themselves are never in the app or in this repository: the competition rules forbid sharing them.

## Tests

```bash
cd backend && DJANGO_DEBUG=1 python manage.py test
cd frontend && npm test && npm run build
```

## Safeguards

The server computes the risk itself. Payments are simulated, limited in amount and rate, and a retry never counts twice. No card is asked for, and sponsors give no e-mail. Shelters sign in with an e-mail, which only the managers see. Photos are checked, made smaller and saved again without their hidden data. The pets and the shelter of the demo are made up.

## To do

Nightly ranking with the full blend, real payments, feedback from shelters.
