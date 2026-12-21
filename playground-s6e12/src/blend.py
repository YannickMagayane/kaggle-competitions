"""Compare les mélanges de modèles sur les prédictions hors pli."""
from itertools import combinations

import numpy as np
from sklearn.metrics import roc_auc_score

from common import ROOT, load


def load_preds():
    """Retourne {nom: (hors pli, test)} pour chaque modèle dont les cinq plis sont terminés."""
    n = len(load()[1])
    preds = {}
    for name in ("lgbm", "fe_te"):
        files = [ROOT / f"out/{name}_{f}.npz" for f in range(5)]
        if all(p.exists() for p in files):
            parts = [np.load(p) for p in files]
            oof = np.zeros(n)
            for p in parts:
                oof[p["va"]] = p["pv"]
            preds[name] = oof, np.mean([p["pt"] for p in parts], axis=0)
    for path in sorted((ROOT / "out").glob("*/*.npz")):
        d = np.load(path)
        preds[path.stem] = d["oof"].astype(float), d["pt"].astype(float)
    return preds


if __name__ == "__main__":
    y, preds = load()[1], load_preds()
    for k in range(1, len(preds) + 1):
        for names in combinations(preds, k):
            print(f"{roc_auc_score(y, np.mean([preds[m][0] for m in names], axis=0)):.5f}  {' + '.join(names)}")
