import pandas as pd
from sklearn.metrics import roc_auc_score

from common import load

X, y, T, _ = load()
print("train", X.shape, "test", T.shape, "| taux de départ", round(y.mean(), 4))
print("cible brute :", pd.read_csv("data/train.csv", usecols=["attrition"]).attrition.value_counts(dropna=False).to_dict())
print("manquants train/test :", int(X.isna().sum().sum()), int(T.isna().sum().sum()))
print("doublons train :", int(X.duplicated().sum()))
num = X.select_dtypes("number").columns
d = X[num].agg(["min", "mean", "max", "nunique"]).T
d["test_mean"] = T[num].mean()
d["auc_seule"] = [roc_auc_score(y, X[c].fillna(X[c].median())) for c in num]
print(d.round(3).to_string())
for c in X.columns.difference(num):
    g = y.groupby(X[c], observed=True).agg(["mean", "size"])
    print(c, {k: (round(m, 3), int(n)) for k, m, n in g.itertuples()})
