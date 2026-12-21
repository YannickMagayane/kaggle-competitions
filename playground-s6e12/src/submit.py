"""Crée out/submission.csv à partir de la moyenne des cinq modèles LightGBM."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import ROOT, load

_, y, _, ids = load()
parts = [np.load(ROOT / f"out/lgbm_{f}.npz") for f in range(5)]
oof = np.full(len(y), np.nan)
for p in parts:
    oof[p["va"]] = p["pv"]
assert not np.isnan(oof).any(), "pli manquant"
print(f"AUC hors pli : {roc_auc_score(y, oof):.5f}")

sample = pd.read_csv(ROOT / "data/sample_submission.csv")
sub = pd.DataFrame({"id": ids, "attrition": np.mean([p["pt"] for p in parts], axis=0)})
assert sub["id"].equals(sample["id"]), "identifiants différents du fichier exemple"
assert list(sub.columns) == list(sample.columns)
assert sub["attrition"].between(0, 1).all()
sub.to_csv(ROOT / "out/submission.csv", index=False)
print(f"{len(sub)} lignes | moyenne prédite {sub['attrition'].mean():.4f} (taux réel train {y.mean():.4f})")
