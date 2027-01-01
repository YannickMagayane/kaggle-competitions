"""Writes shared/risk_cases.json, the examples that both the server and the browser must score the same way."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
from pets.risk import BREEDS, risk  # noqa: E402

rng = random.Random(1)
cases = []
for _ in range(40):
    pet = {"name": rng.choice(["Milo", "No Name Yet", "", "X", " Luna "]), "species": rng.randint(1, 2), "age_months": rng.choice([0, 3, 4, 24, 255]),
           "gender": rng.randint(1, 3), "size": rng.randint(1, 4), "fur": rng.randint(1, 3), "color": rng.randint(1, 7),
           "colors": rng.randint(1, 3), "mixed_breed": rng.random() < 0.5, "vaccinated": rng.randint(1, 3), "dewormed": rng.randint(1, 3),
           "sterilized": rng.randint(1, 3), "health": rng.randint(1, 3), "quantity": rng.choice([1, 2, 20]), "fee": rng.choice([0, 50, 3000]),
           "photos": rng.choice([0, 1, 30]), "has_video": rng.random() < 0.3, 
           "description": rng.choice([
               "", "Sweet  dog\nlooking for a home", "dog DOG dog zzzz",
               "He is playful, loves children and sleeps well. Please call me to adopt.", "可爱 cat"])}
    pet["breed"] = rng.choice([0, *BREEDS[pet["species"]]])
    cases.append({"pet": pet, "risk": risk(pet)})
cases.sort(key=lambda c: c["pet"]["name"] != "Milo")
(HERE / "risk_cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")
