"""Trains and tests the reader of descriptions, and writes shared/text_model.json.

The labelled sentences come from the listings of the competition, which may not be republished: labels.json holds only their
number in a fixed random draw. Usage: python train.py <train.csv of petfinder-adoption-prediction> <folder with model_quantized.onnx and tokenizer.json>
Needs: pandas, numpy, scikit-learn, onnxruntime, tokenizers<1.
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
LABELS = json.loads((HERE / "labels.json").read_text())
TOPICS, KEYWORD_WEIGHT, C = LABELS["topics"], 0.5, 10  # chosen by cross-validation on the training sentences
NETWORK = ["Xenova/all-MiniLM-L6-v2", "onnx/model_quantized.onnx", "751bff37182d3f1213fa05d7196b954e230abad9"]
HARD = r"\b(bite|bites|aggressive|not good with|fierce|injur|sick|limp|blind|skin|shy|scared|timid|kids|children|other dogs|other cats)"
DRAWS = [(None, 70), (r"kid|child|toddler|baby|family", 40), (r"other (dog|cat|pet|animal)|with (cats|dogs)", 35),
         (r"sick|injur|blind|limp|wound|infect|disease|fractur|mange|flu\b|weak", 45),
         (r"bite|aggress|fierce|scared|afraid|fear|shy|timid|growl|hate|fight|not (good|like|suit)|hiss|scratch", 60),
         (r"train|litter|obedi|leash|command|toilet|poo", 25), (r"vaccin|neuter|spay|healthy|vet\b", 25)]


def sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text)]


def test_sentences(listings):
    """170 sentences: 110 at random, 60 with words about health, fear, children or other animals."""
    def usable(s):
        return 20 < len(s) < 150 and not re.search(r"\d{5,}|http|@", s)

    random.seed(7)
    some = [s for t in listings.sample(1500, random_state=7).Description.dropna() for s in sentences(t) if usable(s) and re.search("[a-z]{3}", s)]
    some = random.sample(sorted(set(some)), 110)
    hard = [s for t in listings.sample(6000, random_state=8).Description.dropna() for s in sentences(t) if usable(s) and re.search(HARD, s, re.I)]
    return some + random.sample(sorted(set(hard) - set(some)), 60)


def train_sentences(listings, seen):
    """300 other sentences, drawn by subject."""
    def usable(s):
        return (20 < len(s) < 120 and re.search("[a-z]{3}", s) and s not in seen
                and not re.search(r"\d{4,}|http|@|whatsapp|sms|contact|call me", s, re.I))

    random.seed(21)
    pool, drawn = sorted({s for t in listings.Description.dropna() for s in sentences(t) if usable(s)}), []
    for words, n in DRAWS:
        drawn += random.sample([s for s in pool if s not in drawn and (words is None or re.search(words, s, re.I))], n)
    return drawn


def reader(folder):
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    network = ort.InferenceSession(str(folder / "model_quantized.onnx"))

    def vector(text):
        ids = np.array([tokenizer.encode(text).ids[:128]])
        out = network.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)})[0][0].mean(0)
        return out / np.linalg.norm(out)

    return lambda texts: np.hstack([np.stack([vector(t) for t in texts]), KEYWORD_WEIGHT * keywords(texts)])


def keywords(texts):
    return np.array([[float(bool(re.search(LABELS["keywords"][t], s, re.I))) for t in TOPICS] for s in texts])


def table(labels, n):
    return np.array([[int(t in labels.get(str(i), [])) for t in TOPICS] for i in range(n)])


def f1(real, found):
    return 2 * (real * found).sum() / (real.sum() + found.sum())


def main():
    listings, read = pd.read_csv(sys.argv[1]), reader(Path(sys.argv[2]))
    test = test_sentences(listings)
    train = train_sentences(listings, set(test))
    texts, rows = [], []
    for topic, written in LABELS["written"].items():
        texts += written
        rows += [[int(topic == t) for t in TOPICS]] * len(written)
    for text, topics in LABELS["mixed"]:
        texts.append(text)
        rows.append([int(t in topics) for t in TOPICS])
    X, Y = read(texts + train), np.vstack([rows, table(LABELS["train_labels"], len(train))])
    make = lambda: LogisticRegression(C=C, class_weight="balanced", max_iter=3000)  # noqa: E731
    models, limits = [], []
    for j in range(len(TOPICS)):
        p = cross_val_predict(make(), X, Y[:, j], cv=KFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
        limits.append(float(max(np.arange(0.3, 0.8, 0.05), key=lambda limit: f1(Y[:, j], p > limit))))
        models.append(make().fit(X, Y[:, j]))
    real, T = table(LABELS["test_labels"], len(test)), read(test)
    found = np.stack([m.predict_proba(T)[:, 1] > limit for m, limit in zip(models, limits, strict=True)], 1)
    scores = {"sentences": len(test), "learned": len(X), "f1": round(float(f1(real, found)), 3), "keywords_f1": round(float(f1(real, keywords(test))), 3)}
    print(scores)
    (HERE.parent / "text_model.json").write_text(json.dumps({
        "network": NETWORK, "labels": TOPICS, "keywords": [LABELS["keywords"][t] for t in TOPICS], "keywordWeight": KEYWORD_WEIGHT,
        "weights": [[round(float(w), 4) for w in m.coef_[0]] for m in models], "bias": [round(float(m.intercept_[0]), 4) for m in models],
        "limits": [round(v, 2) for v in limits], "test": scores}, separators=(",", ":")))


if __name__ == "__main__":
    main()
