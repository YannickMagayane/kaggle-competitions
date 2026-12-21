"""Crée out/submission.csv : moyenne des modèles donnés. Usage : submit.py lgbm fe_te xgb_d3 xgb_d5"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from blend import load_preds
from common import ROOT, load

names = sys.argv[1:] or ["lgbm"]
_, y, _, ids = load()
preds = load_preds()
print(f"{' + '.join(names)} | AUC hors pli : {roc_auc_score(y, np.mean([preds[m][0] for m in names], axis=0)):.5f}")

sample = pd.read_csv(ROOT / "data/sample_submission.csv")
sub = pd.DataFrame({"id": ids, "attrition": np.mean([preds[m][1] for m in names], axis=0)})
assert sub["id"].equals(sample["id"]), "identifiants différents du fichier exemple"
assert sub["attrition"].between(0, 1).all()
sub.to_csv(ROOT / "out/submission.csv", index=False)
print(f"{len(sub)} lignes | moyenne prédite {sub['attrition'].mean():.4f} (taux réel train {y.mean():.4f})")
