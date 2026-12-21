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
