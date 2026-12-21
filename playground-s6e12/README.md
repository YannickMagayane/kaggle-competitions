# Playground S6E12 : prédire le départ des employés

[Page de la compétition](https://www.kaggle.com/competitions/playground-series-s6e12). Il faut prédire la probabilité de `attrition`, évaluée par l'AUC ROC.

## Données

699 689 lignes d'entraînement, 299 867 de test, 27 variables, aucune valeur manquante, 17,8 % de départs.
Les variables les plus utiles sont `burnout_score`, `engagement_score` et `manager_support_score`.

## Résultats

| Modèle | AUC, 5 plis | Score public |
|---|---|---|
| LightGBM | 0.83582 | 0.83723 |

[Notebook LightGBM sur Kaggle](https://www.kaggle.com/code/yannickmagayane/s6e12-lightgbm-cv-0-8358)

### Essais sans gain net

Mesurés sur le premier pli seulement (référence LightGBM : 0.83595).

| Essai | AUC |
|---|---|
| LightGBM plus lent | 0.83600 |
| Ratios et prédiction du jeu d'origine | 0.83532 |
| Encodage de cible, valeurs et paires | 0.83476 |
| Régression logistique avec splines | 0.83226 |

## Reproduire

Prérequis : [uv](https://docs.astral.sh/uv/), la CLI Kaggle connectée et le règlement de la compétition accepté. À lancer depuis ce dossier.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

kaggle competitions download playground-series-s6e12 -p data
unzip data/playground-series-s6e12.zip -d data
mkdir -p out

.venv/bin/python src/eda.py                 # exploration
.venv/bin/python src/cv.py lgbm 0 1 2 3 4   # validation croisée
.venv/bin/python src/submit.py              # crée out/submission.csv
```

`src/fe.py` demande aussi, pour les variantes `orig` et `all`, le [jeu de données d'origine](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) dans `data/original/`.

## Fichiers

- `src/common.py` : chargement des données
- `src/cv.py` : validation croisée LightGBM et régression logistique
- `src/features.py`, `src/fe.py` : variables supplémentaires et leur évaluation
- `src/submit.py` : fichier de soumission
- `kernel_lgbm/` : notebook LightGBM commenté
- `kernel/` : XGBoost sur GPU T4
