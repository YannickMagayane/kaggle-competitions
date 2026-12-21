"""Chargement partagé des données de la compétition playground-series-s6e12."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TARGET = "attrition"
SEED = 42


def load():
    """Retourne (X, y, X_test, ids_test) avec des catégories communes à train et test."""
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    y = (train.pop(TARGET) == "Yes").astype("int8")
    ids = test["id"]
    train, test = train.drop(columns="id"), test.drop(columns="id")
    for col in train.columns:
        if pd.api.types.is_numeric_dtype(train[col]) and train[col].dtype != bool:
            train[col], test[col] = train[col].astype("float32"), test[col].astype("float32")
        else:
            a, b = train[col].astype("string"), test[col].astype("string")
            cats = sorted(set(a.dropna()) | set(b.dropna()))
            train[col] = pd.Categorical(a, categories=cats)
            test[col] = pd.Categorical(b, categories=cats)
    return train, y, test, ids
