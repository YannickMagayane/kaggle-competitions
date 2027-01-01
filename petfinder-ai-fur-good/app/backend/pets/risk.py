"""Risk of waiting more than 100 days. Same computation as frontend/src/risk.ts: shared/risk_cases.json checks both."""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

SHARED = Path(__file__).resolve().parents[2] / "shared"
BREEDS = {int(kind): {int(k): v for k, v in names.items()} for kind, names in json.loads((SHARED / "breeds.json").read_text()).items()}
MIXED, OTHER = 307, 0  # the breed numbers are those of the training data


@lru_cache
def model():
    """The small trees exported by the Kaggle notebook, read once."""
    return json.loads((SHARED / "risk_model.json").read_text())


@lru_cache
def known_words():
    return frozenset(model()["words"])


def real_words(text):
    """Different real words of a text: those that many rescuers use. Repeated or random letters count for nothing."""
    return len(set(re.findall(r"[a-z]{2,}", text.lower())) & known_words())


def inputs(pet):
    """pet: dict with the API's field names. Returns the inputs with the names used in training."""
    name = pet["name"].strip().lower()
    return {
        "Type": pet["species"], "Gender": pet["gender"], "MaturitySize": pet["size"], "FurLength": pet["fur"],
        "Vaccinated": pet["vaccinated"], "Dewormed": pet["dewormed"], "Sterilized": pet["sterilized"], "Health": pet["health"],
        "Color1": pet["color"], "Age": pet["age_months"], "Fee": pet["fee"], "Photos": pet["photos"],
        "has_video": int(pet["has_video"]), "Quantity": pet["quantity"], "mixed_breed": int(pet["mixed_breed"] or pet["breed"] == MIXED),
        "named": int(len(name) > 1 and "no name" not in name), "KnownWords": real_words(pet["description"]),
        "n_colors": pet["colors"], "breed": pet["breed"],
    }


def risk(pet):
    """Probability, from 0 to 1, that the pet still waits after 100 days."""
    values, z = inputs(pet), 0.0
    for node in model()["trees"]:
        while isinstance(node, list):  # a split: [input, limit, left, right, mean]
            value, limit = values[node[0]], node[1]
            node = node[2] if (value in limit if isinstance(limit, list) else value <= limit) else node[3]
        z += node
    return 1 / (1 + math.exp(-z))
