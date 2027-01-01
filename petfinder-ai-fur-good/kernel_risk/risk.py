"""Which pets risk waiting a long time? Model behind the sponsorship app. Runs on Kaggle (GPU T4, with internet).

Target: AdoptionSpeed 4, no adoption after 100 days of being listed. Only facts that a shelter types in the app are
used: no rescuer identity and no listing history, so the same model works for a new shelter.

- Folds are grouped by rescuer: the same rescuer never appears in both training and validation.
- Compared with two baselines: the same risk for everyone, and a simple rule on age.
- Checks: AUC, average precision, how many of the top 10 % really wait, calibration, and the error of each group.
- Output: metrics.json, out-of-fold predictions, and the small tree model of the app as JSON, which can run in the browser.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORIES = ["Type", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "Color1"]
NUMBERS = ["log_listed", "log_age", "baby", "log_fee", "free", "log_photos", "no_photo", "has_video", "Quantity", "mixed_breed",
           "named", "log_words", "n_colors"]
MORE_CATEGORIES = ["State", "Breed2", "Color2", "Color3"]  # only for the trees: the app's linear model stays small
# The app's model: only what its form asks. Breeds with fewer than 40 listings count as 0, "other".
APP_BREEDS = [20, 69, 78, 103, 109, 128, 141, 152, 179, 189, 195, 205, 213, 218, 307,
              243, 247, 254, 264, 265, 266, 283, 285, 292, 299, 303, 306]
APP_NUMBERS = ["Age", "Fee", "Photos", "has_video", "Quantity", "mixed_breed", "named", "KnownWords", "n_colors"]
APP_INPUTS = [*CATEGORIES, *APP_NUMBERS, "breed"]
APP_ONLY = ["Age", "Fee", "Photos", "KnownWords", "breed"]  # already in the other models under another form
NEVER_RAISE = ["Photos", "KnownWords", "named", "has_video"]  # a more complete listing must never look worse in the app
FOLDS, SEED = 5, 42
# The photo network of the app runs on the shelter's own device: the same file is used here, so that both see the same thing.
SMALL = ("Xenova/clip-vit-base-patch32", "onnx/vision_model_quantized.onnx")
REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
ROUNDS = {"trees": 300, "speed_trees": 250, "cat": 900, "app": 200}  # fixed in advance, no early stopping


def data_folder():
    root = Path("/kaggle/input")
    return next(p for d in ("*", "*/*") for p in root.glob(f"{d}/petfinder-adoption-prediction"))


def writing(text):
    """How the description is written, whatever its language."""
    size = text.str.len().clip(lower=1)
    return pd.DataFrame({
        "characters": text.str.len(), "sentences": text.str.count(r"[.!?\n]+"),
        "capitals": text.str.count(r"[A-Z]") / size, "digits": text.str.count(r"[0-9]") / size,
        "exclamations": text.str.count("!") / size, "other_alphabet": text.str.count(r"[^\x00-\x7f]") / size,
    }).astype(float)


def photo_files(folder, pets, most=4):
    """First photos of each pet, in order. Returns (paths, index of the pet of each path)."""
    found = {}
    for path in Path(folder).glob("*.jpg"):
        pet, _, number = path.stem.rpartition("-")
        found.setdefault(pet, []).append((int(number), path))
    paths, owners = [], []
    for i, pet in enumerate(pets):
        for _, path in sorted(found.get(pet, []))[:most]:
            paths.append(path)
            owners.append(i)
    return paths, np.array(owners, dtype=int)


def mean_per_pet(vectors, owners, n):
    """Mean of the unit vectors of each pet's photos. Pets without a photo get zeros."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    out, count = np.zeros((n, vectors.shape[1]), "float32"), np.bincount(owners, minlength=n)
    np.add.at(out, owners, unit)
    return out / np.maximum(count, 1)[:, None]


def photo_vectors(paths, owners, n):
    """Describes photos with pretrained networks, DINOv2 and a large CLIP. They never see the adoption speed."""
    import torch
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModel, CLIPVisionModelWithProjection

    prepare = transforms.Compose([transforms.Resize(224, interpolation=3), transforms.CenterCrop(224), transforms.ToTensor()])

    class Photos(torch.utils.data.Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            with Image.open(paths[i]) as image:
                return prepare(image.convert("RGB"))

    def scale(mean, std):
        return tuple(torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (mean, std))

    networks = {
        "dino": (AutoModel.from_pretrained("facebook/dinov2-base"), scale([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                 lambda o: o.last_hidden_state[:, 0]),
        "clip": (CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14"),
                 scale([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]), lambda o: o.image_embeds),
    }
    out = {name: [] for name in networks}
    for model, _, _ in networks.values():
        model.cuda().eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for batch in torch.utils.data.DataLoader(Photos(), batch_size=128, num_workers=4):
            batch = batch.cuda()
            for name, (model, (mean, std), take) in networks.items():
                out[name].append(take(model(pixel_values=(batch - mean) / std)).float().cpu().numpy())
    return {name: mean_per_pet(np.concatenate(v), owners, n) for name, v in out.items()}


def prepare_small(image):
    """Shortest side 224, bicubic, middle square. The app does exactly the same in frontend/src/look.ts."""
    from PIL import Image
    short = min(image.size)
    w, h = (max(224, side * 224 // short) for side in image.size)
    left, top = (w - 224) // 2, (h - 224) // 2
    image = image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC).crop((left, top, left + 224, top + 224))
    return ((np.asarray(image, "float32") / 255 - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1).astype("float32")


def cover_vectors(paths, owners, n):
    """Describes the first photo of each pet with the small network of the app. Pets without a photo get zeros."""
    from concurrent.futures import ThreadPoolExecutor

    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from PIL import Image

    def read(path):
        with Image.open(path) as image:
            return prepare_small(image)

    run = ort.InferenceSession(hf_hub_download(*SMALL, revision=REVISION), providers=["CPUExecutionProvider"])
    pets, first = np.unique(owners, return_index=True)
    out, name = np.zeros((n, 512), "float32"), run.get_inputs()[0].name
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, len(pets), 32):
            batch = np.stack(list(pool.map(read, [paths[j] for j in first[i:i + 32]])))
            v = run.run(["image_embeds"], {name: batch})[0]
            out[pets[i:i + 32]] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def text_vectors(texts):
    """Describes names and descriptions with a multilingual network: many are in Malay or Chinese."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = "intfloat/multilingual-e5-base"
    tokenizer, model, out = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).cuda().eval(), []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), 64):
            batch = tokenizer([f"query: {t}" for t in texts[i:i + 64]], padding=True, truncation=True, max_length=256,
                              return_tensors="pt").to("cuda")
            h, mask = model(**batch).last_hidden_state.float(), batch["attention_mask"][..., None]
            out.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
    vectors = np.concatenate(out)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def words_of(text):
    """The different words of a text, in Latin letters. Same rule as in the app."""
    return set(re.findall(r"[a-z]{2,}", text.lower()))


def vocabulary(frame, listings=30, rescuers=15):
    """Words that many rescuers use. The app counts only these, so repeated or random letters never lower a risk.

    The target is not used here. Words of a few rescuers, such as names, are left out.
    """
    seen, who = {}, {}
    for text, rescuer in zip(frame["Description"].fillna(""), frame["RescuerID"], strict=True):
        for word in words_of(text):
            seen[word] = seen.get(word, 0) + 1
            who.setdefault(word, set()).add(rescuer)
    return sorted(w for w, n in seen.items() if n >= listings and len(who[w]) >= rescuers)


def features(frame, known=()):
    """One row per listing. known: the words that count, from vocabulary()."""
    X = frame[CATEGORIES].astype(str)
    text = frame["Description"].fillna("")
    name = frame["Name"].fillna("").str.lower()
    X["log_age"], X["baby"] = np.log1p(frame["Age"]), (frame["Age"] <= 3).astype(float)  # age in months
    X["log_fee"], X["free"] = np.log1p(frame["Fee"]), (frame["Fee"] == 0).astype(float)
    X["log_photos"], X["no_photo"] = np.log1p(frame["PhotoAmt"]), (frame["PhotoAmt"] == 0).astype(float)
    X["has_video"] = (frame["VideoAmt"] > 0).astype(float)
    X["Quantity"] = frame["Quantity"].astype(float)
    X["mixed_breed"] = ((frame["Breed1"] == 307) | (frame["Breed2"] > 0)).astype(float)  # 307: "Mixed Breed"
    X["named"] = (~name.str.contains("no name") & (name.str.len() > 1)).astype(float)
    X["log_words"] = np.log1p(text.str.split().str.len())
    X["n_colors"] = (frame[["Color1", "Color2", "Color3"]] > 0).sum(axis=1).astype(float)
    X["care"] = (frame[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(axis=1).astype(float)  # 1: yes
    X["care_unknown"] = (frame[["Vaccinated", "Dewormed", "Sterilized"]] == 3).sum(axis=1).astype(float)
    X["photos_per_pet"], X["fee_per_pet"] = frame["PhotoAmt"] / frame["Quantity"], frame["Fee"] / frame["Quantity"]
    for c in MORE_CATEGORIES:
        X[c] = frame[c].astype(int)
    X["Breed1"], X["Description"] = frame["Breed1"].astype(int), text
    X["Age"], X["Fee"], X["Photos"] = (frame[c].astype(float) for c in ("Age", "Fee", "PhotoAmt"))
    # How many listings the same rescuer has: a shelter can type it. Who the rescuer is stays unknown to the models.
    X["Listed"] = frame.groupby("RescuerID")["RescuerID"].transform("size").astype(float)
    X["log_listed"] = np.log1p(X["Listed"])
    known = set(known)
    X["KnownWords"] = text.map(lambda t: len(words_of(t) & known)).astype(float)
    X["breed"] = X["Breed1"].where(X["Breed1"].isin(APP_BREEDS), 0)
    return X.join(writing(text))


def linear():
    """Small enough for the browser: one weight per number and per category value."""
    encode = ColumnTransformer([("numbers", StandardScaler(), NUMBERS),
                                ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES)])
    return make_pipeline(encode, LogisticRegression(max_iter=2000))


def linear_text():
    encode = ColumnTransformer([("numbers", StandardScaler(), NUMBERS),
                                ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                                ("text", TfidfVectorizer(min_df=10, max_features=20000, sublinear_tf=True), "Description")])
    return make_pipeline(encode, LogisticRegression(max_iter=2000))


class Trees:
    """LightGBM on the same facts, with the breed as a category. Mean of three seeds."""

    @staticmethod
    def table(X):
        return X.drop(columns=["Description", *APP_ONLY]).astype({**dict.fromkeys(CATEGORIES, int), "Breed1": int})

    def fit(self, X, y):
        import lightgbm as lgb
        params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=50, verbose=-1)
        data = lgb.Dataset(self.table(X), y, categorical_feature=["Breed1", *MORE_CATEGORIES], free_raw_data=False)
        self.models = [lgb.train({**params, "seed": seed}, data, ROUNDS["trees"]) for seed in range(3)]
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict(self.table(X)) for m in self.models], axis=0)
        return np.stack([1 - p, p], 1)


class SpeedTrees(Trees):
    """Same trees, but they learn the five adoption speeds, which say more than waits or not."""

    def fit(self, X, speed):
        import lightgbm as lgb
        params = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=12, min_data_in_leaf=40,
                      feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=50, verbose=-1)
        data = lgb.Dataset(self.table(X), speed, categorical_feature=["Breed1", *MORE_CATEGORIES], free_raw_data=False)
        self.models = [lgb.train({**params, "seed": seed}, data, ROUNDS["speed_trees"]) for seed in range(3)]
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict(self.table(X)) for m in self.models], axis=0)[:, 4]
        return np.stack([1 - p, p], 1)


class AppTrees:
    """Two hundred small trees on the answers of the app's form: light enough for the browser."""

    @staticmethod
    def table(X):
        return X[APP_INPUTS].astype({**dict.fromkeys(APP_INPUTS, float), "breed": int})

    def fit(self, X, y):
        import lightgbm as lgb
        table = self.table(X)
        params = dict(objective="binary", learning_rate=0.07, num_leaves=8, min_data_in_leaf=40, feature_fraction=0.5,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=50, verbose=-1, seed=0,
                      monotone_constraints=[-int(c in NEVER_RAISE) for c in table])
        self.model = lgb.train(params, lgb.Dataset(table, y, categorical_feature=["breed"]), ROUNDS["app"])
        return self

    def predict_proba(self, X):
        p = self.model.predict(self.table(X))
        return np.stack([1 - p, p], 1)


class AppPhotoTrees(AppTrees):
    """The app's trees with a summary of the first photo."""

    @staticmethod
    def table(X):
        return AppTrees.table(X).join(X[[c for c in X if c.startswith("small_")]])


class Dense:
    """Logistic regression on the photo and text vectors."""

    def fit(self, V, y):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=500)).fit(V, y)
        return self

    def predict_proba(self, V):
        return self.model.predict_proba(V)


class Cat:
    """CatBoost, with every category and the breed handled as such."""

    columns = [*CATEGORIES, "Breed1", *MORE_CATEGORIES]

    def table(self, X):
        return X.drop(columns=["Description", *APP_ONLY]).astype(dict.fromkeys(self.columns, str))

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.model = CatBoostClassifier(iterations=ROUNDS["cat"], depth=6, learning_rate=0.03, l2_leaf_reg=8, random_seed=0, verbose=0,
                                        allow_writing_files=False, cat_features=self.columns).fit(self.table(X), y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.table(X))


def measure(y, p):
    top = np.argsort(-p, kind="stable")[:max(1, len(y) // 10)]
    return {"auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "precision_top_10pct": y[top].mean(), "brier": brier_score_loss(y, p)}


MODELS = {"linear": linear, "linear_text": linear_text, "trees": Trees, "speed_trees": SpeedTrees, "cat": Cat, "app": AppTrees}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def blend(risks, y, groups, seed=7):
    """Logistic blend of the risks. Every row is scored by weights fitted on other rescuers, on another split."""
    Z, out = np.stack([logit(p) for p in risks], 1), np.zeros(len(y))
    for tr, va in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(Z, y, groups):
        out[va] = LogisticRegression().fit(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
    return out


def gain(y, old, new, groups, rounds=300):
    """AUC of new minus old, with a 95 % interval from resampling whole rescuers."""
    rng = np.random.default_rng(0)
    rows = [np.asarray(i) for i in pd.Series(range(len(y))).groupby(np.asarray(groups)).apply(list)]
    diffs = []
    for _ in range(rounds):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        if 0 < y[i].sum() < len(i):
            diffs.append(roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return roc_auc_score(y, new) - roc_auc_score(y, old), low, high


def shorten(vectors, tr, size=24):
    """The main directions of each kind of vector, found on the training rows, as columns for the trees."""
    parts = []
    for name, V in vectors.items():
        short = PCA(min(size, V.shape[1]), random_state=0).fit(V[tr]).transform(V)
        parts.append(pd.DataFrame(short, columns=[f"{name}_{i}" for i in range(short.shape[1])]))
    return pd.concat(parts, axis=1)


def evaluate(frame, models=MODELS, vectors=None):
    """Out-of-fold risk of every model. vectors: {name: array}, one row per listing. Returns (target, {name: risk})."""
    words = vocabulary(frame)
    X, y = features(frame, words), (frame["AdoptionSpeed"] == 4).to_numpy(int)
    speed = frame["AdoptionSpeed"].to_numpy(int)
    if vectors:
        models = {**models, "dense": Dense, "trees_deep": Trees, "speed_trees_deep": SpeedTrees}
        small = {k: v for k, v in vectors.items() if k == "small"}
        vectors = {k: v for k, v in vectors.items() if k != "small"}
        V = np.hstack(list(vectors.values()))
        if small:
            models["app_photo"] = AppPhotoTrees
    out = {m: np.zeros(len(y)) for m in ("constant", "age_rule", *models)}
    for tr, va in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y, frame["RescuerID"]):
        out["constant"][va] = y[tr].mean()
        ages = pd.cut(frame["Age"], [-1, 3, 12, 1000], labels=False).to_numpy()
        rates = {a: y[tr][ages[tr] == a].mean() for a in range(3)}
        out["age_rule"][va] = [rates[a] for a in ages[va]]
        deep = X.reset_index(drop=True).join(shorten(vectors, tr)) if vectors else None
        photo = X.reset_index(drop=True).join(shorten(small, tr)) if vectors and small else None
        for name, make in models.items():
            target = speed if make is SpeedTrees else y
            if make is Dense:
                out[name][va] = make().fit(V[tr], target[tr]).predict_proba(V[va])[:, 1]
            else:
                A = photo if name == "app_photo" else deep if name.endswith("_deep") else X
                out[name][va] = make().fit(A.iloc[tr], target[tr]).predict_proba(A.iloc[va])[:, 1]
    out["mean"] = np.mean([out[m] for m in models if m not in ("linear", "app", "app_photo")], axis=0)
    out["blend"] = blend([out[m] for m in models if m not in ("app", "app_photo")], y, frame["RescuerID"])
    return y, out


def export(frame):
    """The app's trees, fitted on all rows, as plain lists.

    A split is [input, limit, left, right, mean]. Left when the value is at most the limit, or is in it for a list of breeds.
    mean is the average score of the listings that reach the split: the app uses it to explain a risk. A leaf is its score.
    """
    words = vocabulary(frame)
    X, y = features(frame, words), (frame["AdoptionSpeed"] == 4).to_numpy(int)
    return {"inputs": APP_INPUTS, "breeds": APP_BREEDS, "words": words, "trees": plain_trees(AppTrees().fit(X, y))}


def export_photo(frame, small):
    """The app's trees with the first photo, and how to shorten the 512 numbers of its network to 24."""
    X, y = features(frame, vocabulary(frame)).reset_index(drop=True), (frame["AdoptionSpeed"] == 4).to_numpy(int)
    short = PCA(24, random_state=0).fit(small)
    mean, axes = short.mean_.round(6), short.components_.round(6)
    X = X.join(pd.DataFrame((small - mean) @ axes.T, columns=[f"small_{i}" for i in range(24)]))
    fitted = AppPhotoTrees().fit(X, y)
    model = {"network": [*SMALL, REVISION], "mean": mean.tolist(), "axes": axes.tolist(), "trees": plain_trees(fitted)}
    gap = np.abs(score_exported(model, X, AppPhotoTrees) - fitted.predict_proba(X)[:, 1]).max()
    assert gap < 2e-3, gap
    return model


def plain_trees(fitted):
    """Fitted trees as plain lists, see export."""
    names = fitted.model.feature_name()

    def walk(node):
        if "leaf_value" in node:
            return round(node["leaf_value"], 5), node["leaf_count"]
        (left, a), (right, b) = walk(node["left_child"]), walk(node["right_child"])
        means = [n[4] if isinstance(n, list) else n for n in (left, right)]
        breeds = node["decision_type"] == "=="
        limit = [int(v) for v in node["threshold"].split("||")] if breeds else node["threshold"]
        return [names[node["split_feature"]], limit, left, right, round((means[0] * a + means[1] * b) / (a + b), 5)], a + b

    return [walk(t["tree_structure"])[0] for t in fitted.model.dump_model()["tree_info"]]


def facts(frame):
    """Share of pets still waiting after 100 days, per group. Totals only, no listing: the app can show them."""
    waits = (frame["AdoptionSpeed"] == 4).astype(float)
    words = frame["Description"].fillna("").str.split().str.len()
    cuts = {
        "photos": (frame["PhotoAmt"], [-1, 0, 1, 3, 5, np.inf], ["None", "1", "2 to 3", "4 to 5", "6 or more"]),
        "words": (words, [-1, 10, 30, 60, 120, np.inf], ["Up to 10", "11 to 30", "31 to 60", "61 to 120", "More than 120"]),
        "age": (frame["Age"], [-1, 3, 12, 36, np.inf], ["Up to 3 months", "4 to 12 months", "1 to 3 years", "Over 3 years"]),
    }
    out = {"listings": len(frame), "share": float(waits.mean())}
    for name, (values, edges, labels) in cuts.items():
        groups = waits.groupby(pd.cut(values, edges, labels=labels), observed=True).agg(["mean", "size"])
        out[name] = [{"label": str(k), "share": float(g["mean"]), "listings": int(g["size"])} for k, g in groups.iterrows()]
    return out


def who_gets_help(frame, y, risks, site=100, funded=10, rounds=2000):
    """What the order of the pets changes for the money. Uses out-of-fold risks only.

    reach: on random sites of 100 pets with money for 10, how many of the 10 really wait over 100 days, per order.
    groups: the groups that a company can sponsor in the app, and the share that waits among its tenth judged most at risk.
    """
    rng, n = np.random.default_rng(0), len(y)
    orders = {"random": rng.random(n), "oldest first": frame["Age"] + rng.random(n) / 10, "app": risks["app"], "blend": risks["blend"]}
    sites = [rng.choice(n, site, replace=False) for _ in range(rounds)]
    reach = {}
    for name, order in orders.items():
        order = np.asarray(order)
        hits = [y[s[np.argsort(-order[s])[:funded]]].sum() for s in sites]
        reach[name] = {"mean": float(np.mean(hits)), "low": float(np.percentile(hits, 2.5)), "high": float(np.percentile(hits, 97.5))}
    masks = {"not_vaccinated": frame["Vaccinated"] == 2, "not_sterilised": frame["Sterilized"] == 2, "over_one_year": frame["Age"] > 12,
             "dogs": frame["Type"] == 1, "cats": frame["Type"] == 2}
    groups = {}
    for name, mask in masks.items():
        rows = np.flatnonzero(mask)
        top = rows[np.argsort(-np.asarray(risks["app"])[rows])[:max(1, len(rows) // 10)]]
        groups[name] = {"listings": len(rows), "share": float(y[rows].mean()), "top": float(y[top].mean())}
    return {"site": site, "funded": funded, "reach": reach, "groups": groups}


def score_exported(model, X, kind=AppTrees):
    """Same computation as the app. Used to check the export."""
    def score(node, row):
        while isinstance(node, list):
            value, limit = row[node[0]], node[1]
            node = node[2] if (value in limit if isinstance(limit, list) else value <= limit) else node[3]
        return node

    z = np.array([sum(score(t, row) for t in model["trees"]) for row in kind.table(X).to_dict("records")])
    return 1 / (1 + np.exp(-z))


def describe(frame, images):
    """Photo and text vectors of every listing."""
    paths, owners = photo_files(images, frame["PetID"])
    print(f"{len(paths)} photos for {len(np.unique(owners))} of {len(frame)} listings", flush=True)
    vectors = photo_vectors(paths, owners, len(frame))
    vectors["small"] = cover_vectors(paths, owners, len(frame))
    vectors["text"] = text_vectors((frame["Name"].fillna("") + ". " + frame["Description"].fillna("")).tolist())
    return vectors


def main():
    folder = data_folder()
    frame = pd.read_csv(folder / "train/train.csv")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime==1.23.2"], check=True)
    vectors = describe(frame, folder / "train_images")
    np.savez_compressed("vectors.npz", PetID=frame["PetID"].to_numpy(str), **{k: v.astype("float16") for k, v in vectors.items()})
    y, risks = evaluate(frame, vectors=vectors)
    table = pd.DataFrame({m: measure(y, p) for m, p in risks.items()}).T
    print(f"{len(y)} listings, {y.mean():.3f} still waiting after 100 days")
    print(table.round(4).to_string())
    best = "blend"  # chosen in advance, not because it scores best here
    p = risks[best]
    change, low, high = gain(y, risks["trees"], p, frame["RescuerID"])
    print(f"gain over the trees alone: {change:+.4f}, 95 % interval {low:+.4f} to {high:+.4f}")
    change, low, high = gain(y, risks["app"], risks["app_photo"], frame["RescuerID"])
    print(f"gain of the photo in the app: {change:+.4f}, 95 % interval {low:+.4f} to {high:+.4f}")
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    tenths = [(float(p[bins == b].mean()), float(y[bins == b].mean())) for b in np.unique(bins)]
    print("calibration (predicted/real):", ", ".join(f"{a:.3f}/{b:.3f}" for a, b in tenths))
    groups = {"dogs": frame["Type"] == 1, "cats": frame["Type"] == 2, "under 4 months": frame["Age"] <= 3,
              "over 1 year": frame["Age"] > 12, "no photo": frame["PhotoAmt"] == 0, "several pets": frame["Quantity"] > 1}
    errors = {g: {"rows": int(m.sum()), "real": float(y[m].mean()), "predicted": float(p[m].mean()),
                  "auc": float(roc_auc_score(y[m], p[m]))} for g, m in groups.items()}
    print(pd.DataFrame(errors).T.round(3).to_string())
    model = export(frame)
    X = features(frame, vocabulary(frame))
    gap = np.abs(score_exported(model, X) - AppTrees().fit(X, y).predict_proba(X)[:, 1]).max()
    assert gap < 1e-3, gap
    Path("model.json").write_text(json.dumps(model, separators=(",", ":")))
    Path("photo_model.json").write_text(json.dumps(export_photo(frame, vectors["small"]), separators=(",", ":")))
    seen = (frame["PhotoAmt"] > 0).to_numpy()
    photo = {"gain": [change, low, high], **{m: measure(y[seen], risks[m][seen]) for m in ("app", "app_photo")}}
    print("only listings with a photo:", json.dumps(photo, default=float))
    Path("metrics.json").write_text(json.dumps({"best": best, "photo": photo,
        "models": table.to_dict("index"), "groups": errors}, indent=1, default=float))
    money = who_gets_help(frame, y, risks)
    print(f"really waiting among {money['funded']} pets helped out of {money['site']}:")
    print(pd.DataFrame(money["reach"]).T.round(2).to_string())
    print(pd.DataFrame(money["groups"]).T.round(3).to_string())
    Path("facts.json").write_text(json.dumps({**facts(frame), "money": money}, indent=1))
    pd.DataFrame({"PetID": frame["PetID"], "waits": y, **risks}).to_csv("oof.csv", index=False)
    print(f"best: {best} | CV AUC {table.loc[best, 'auc']:.4f}")
    print("DONE")


if __name__ == "__main__":
    main()
