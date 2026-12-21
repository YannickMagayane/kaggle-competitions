"""Variables supplémentaires. Les encodages de cible n'utilisent que le pli d'entraînement."""
from itertools import combinations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import ROOT, SEED, TARGET

KEYS = ["burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score",
        "salary_hike_pct", "overtime_hours_per_week", "years_since_promotion", "perceived_ai_job_risk",
        "performance_rating", "commute_minutes", "job_role", "work_mode", "job_level"]


def add_ratios(X):
    """Combinaisons calculées ligne par ligne, sans utiliser la cible."""
    X = X.copy()
    X["net_strain"] = X.burnout_score - X.engagement_score
    X["support_sum"] = X.manager_support_score + X.engagement_score + X.work_life_balance_score
    X["income_per_level"] = X.monthly_income / X.job_level
    X["promo_share"] = X.years_since_promotion / (X.years_at_company + 1)
    X["tenure_share"] = X.years_at_company / (X.total_working_years + 1)
    X["income_vs_role"] = X.monthly_income / X.groupby(["job_role", "job_level"], observed=True).monthly_income.transform("mean")
    return X


def add_original(X):
    """Prédiction d'un modèle entraîné sur le jeu de données public d'origine."""
    orig = pd.read_csv(ROOT / "data/original/employee_attrition_hr_2026.csv")
    yo = (orig[TARGET] == "Yes").astype(int)
    Xo = pd.DataFrame(index=orig.index)
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            Xo[c] = pd.Categorical(orig[c].astype(str), categories=X[c].cat.categories)
        else:
            Xo[c] = orig[c].astype("float32")
    model = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=6, colsample_bytree=0.4,
                               min_child_samples=40, reg_lambda=10, n_jobs=6, random_state=SEED, verbose=-1).fit(Xo, yo)
    return X.assign(orig_pred=model.predict_proba(X)[:, 1].astype("float32"))


def _codes(frame, cols):
    return frame.groupby(list(cols), observed=True, sort=False).ngroup().to_numpy()


def _encode(codes, y, size, prior, smooth):
    n = np.bincount(codes, minlength=size)
    s = np.bincount(codes, weights=y, minlength=size)
    return ((s + prior * smooth) / (n + smooth)).astype("float32")


def target_encode(full, tr, y_tr, smooth=20):
    """Encode valeurs et paires de KEYS. `full` contient toutes les lignes, `tr` les positions d'entraînement.

    Les lignes d'entraînement reçoivent un encodage calculé sans elles (cinq plis internes).
    """
    inner = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(tr, y_tr))
    prior, out = y_tr.mean(), {}
    for cols in [(k,) for k in KEYS] + list(combinations(KEYS, 2)):
        codes = _codes(full, cols)
        size, ctr = codes.max() + 1, codes[tr]
        col = _encode(ctr, y_tr, size, prior, smooth)[codes]
        for a, b in inner:
            col[tr[b]] = _encode(ctr[a], y_tr[a], size, prior, smooth)[ctr[b]]
        out["te_" + "_x_".join(cols)] = col
    return pd.DataFrame(out, index=full.index)
