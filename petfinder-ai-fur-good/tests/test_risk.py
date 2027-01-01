"""Checks on made-up listings: no competition data is needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernel_risk"))
import risk as r


@pytest.fixture(autouse=True)
def few_rounds(monkeypatch):
    monkeypatch.setattr(r, "ROUNDS", dict.fromkeys(r.ROUNDS, 30))


@pytest.fixture
def listings():
    rng, n = np.random.default_rng(0), 1200
    frame = pd.DataFrame({c: rng.integers(1, 4, n) for c in r.CATEGORIES})
    frame = frame.assign(Type=rng.integers(1, 3, n), Age=rng.integers(0, 60, n), Fee=rng.choice([0, 50], n), Quantity=1,
                         PhotoAmt=rng.integers(0, 6, n), VideoAmt=0, Breed1=rng.choice([265, 307], n), Breed2=0, Color2=2, Color3=0,
                         State=rng.choice([41326, 41401], n), Name=rng.choice(["Milo", "No Name Yet", None], n),
                         Description=rng.choice(["a very sweet dog looking for a home", None], n),
                         RescuerID=rng.integers(0, 200, n).astype(str), PetID=[f"p{i}" for i in range(n)])
    waits = rng.random(n) < 1 / (1 + np.exp(2 - frame["Age"] / 15))
    return frame.assign(AdoptionSpeed=np.where(waits, 4, rng.integers(0, 4, n)))


def test_features_ignore_the_answer_and_the_rescuer(listings):
    other = listings.assign(AdoptionSpeed=0, RescuerID="x" + listings["RescuerID"])  # only how many pets a rescuer lists may count
    pd.testing.assert_frame_equal(r.features(listings), r.features(other))
    assert not r.features(listings).isna().any().any()


def test_writing_handles_empty_and_foreign_text():
    w = r.writing(pd.Series(["", "HELLO! 24", "可爱"]))
    assert np.isfinite(w.to_numpy()).all()
    assert w["capitals"].tolist()[:2] == [0, 5 / 9] and w["other_alphabet"].iloc[2] == 1


def test_photos_are_sorted_and_limited(tmp_path):
    for name in ("a-10", "a-2", "a-1", "c-1", "z-1"):
        (tmp_path / f"{name}.jpg").touch()
    paths, owners = r.photo_files(tmp_path, ["a", "b", "c"], most=2)
    assert [p.stem for p in paths] == ["a-1", "a-2", "c-1"] and owners.tolist() == [0, 0, 2]


def test_mean_per_pet_ignores_length_and_handles_missing_photos():
    out = r.mean_per_pet(np.array([[2.0, 0], [0, 5], [3, 0]]), np.array([0, 0, 2]), 3)
    np.testing.assert_allclose(out, [[0.5, 0.5], [0, 0], [1, 0]])


def test_the_model_beats_the_baselines(listings):
    names = ("linear", "trees", "speed_trees", "app")
    y, risks = r.evaluate(listings, {m: r.MODELS[m] for m in names})
    assert min(r.measure(y, risks[m])["auc"] for m in names) > 0.6 > r.measure(y, risks["constant"])["auc"]


def test_the_blend_never_learns_from_the_row_it_scores(listings):
    y = (listings["AdoptionSpeed"] == 4).to_numpy(int)
    noise = [np.random.default_rng(i).random(len(y)) for i in range(5)]
    assert abs(r.measure(y, r.blend(noise, y, listings["RescuerID"]))["auc"] - 0.5) < 0.06


def test_gain_is_zero_for_the_same_risk_and_positive_for_a_better_one(listings):
    y = (listings["AdoptionSpeed"] == 4).to_numpy(int)
    noise = np.random.default_rng(0).random(len(y))
    assert r.gain(y, noise, noise, listings["RescuerID"], 20) == (0, 0, 0)
    assert r.gain(y, noise, noise + y, listings["RescuerID"], 20)[1] > 0


def test_dense_learns_from_vectors():
    rng = np.random.default_rng(0)
    V = rng.normal(size=(600, 20))
    y = (V[:, 0] + rng.normal(size=600) > 0).astype(int)
    p = r.Dense().fit(V[:400], y[:400]).predict_proba(V[400:])[:, 1]
    assert r.measure(y[400:], p)["auc"] > 0.7


def test_useful_vectors_improve_the_risk(listings):
    y = (listings["AdoptionSpeed"] == 4).to_numpy(int)
    V = np.random.default_rng(1).normal(size=(len(y), 8)) + y[:, None] * 0.5
    _, risks = r.evaluate(listings, {"trees": r.Trees}, {"photo": V})
    scores = {m: r.measure(y, p)["auc"] for m, p in risks.items()}
    assert scores["trees_deep"] > scores["trees"] and scores["dense"] > 0.7


def test_the_small_photo_network_only_feeds_the_app_model(listings):
    y = (listings["AdoptionSpeed"] == 4).to_numpy(int)
    V = np.random.default_rng(1).normal(size=(len(y), 8))
    models = {"trees": r.Trees, "app": r.AppTrees}
    _, without = r.evaluate(listings, models, {"photo": V})
    _, risks = r.evaluate(listings, models, {"photo": V, "small": V + y[:, None] * 0.5})
    np.testing.assert_allclose(risks["blend"], without["blend"])
    assert r.measure(y, risks["app_photo"])["auc"] > r.measure(y, risks["app"])["auc"]


def test_the_exported_model_gives_the_same_risk(listings):
    X, y = r.features(listings, r.vocabulary(listings)), (listings["AdoptionSpeed"] == 4).to_numpy(int)
    expected = r.AppTrees().fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_allclose(r.score_exported(r.export(listings), X), expected, atol=1e-3)


def test_a_more_complete_listing_never_looks_worse(listings):
    X, model = r.features(listings, r.vocabulary(listings)), r.export(listings)
    before = r.score_exported(model, X)
    for column in r.NEVER_RAISE:
        assert (r.score_exported(model, X.assign(**{column: X[column] + 1})) <= before + 1e-9).all()


def test_rare_breeds_count_as_other(listings):
    assert r.features(listings.assign(Breed1=1))["breed"].eq(0).all()


def test_facts_hold_totals_only(listings):
    found = r.facts(listings)
    for name in ("photos", "words", "age"):
        assert sum(g["listings"] for g in found[name]) == found["listings"] == len(listings)
        weighted = sum(g["share"] * g["listings"] for g in found[name]) / len(listings)
        assert abs(weighted - found["share"]) < 1e-9


def test_a_better_order_helps_more_pets_that_wait(listings):
    y = (listings["AdoptionSpeed"] == 4).to_numpy(int)
    money = r.who_gets_help(listings, y, {"app": y + 0.0, "blend": -y - 0.0}, rounds=50)
    reach = money["reach"]
    assert reach["app"]["mean"] > reach["random"]["mean"] > reach["blend"]["mean"]
    assert set(money["groups"]) == {"not_vaccinated", "not_sterilised", "over_one_year", "dogs", "cats"}
    assert money["groups"]["dogs"]["listings"] + money["groups"]["cats"]["listings"] == len(listings)


def test_only_real_different_words_count(listings):
    frame = listings.copy()
    frame["RescuerID"] = [f"r{i % 20}" for i in range(len(frame))]
    frame["Description"] = ["gentle dog"] * (len(frame) - 2) + ["dog DOG dog zzzz qqqq", "zzzz"]
    assert r.vocabulary(frame) == ["dog", "gentle"]
    assert r.features(frame, r.vocabulary(frame))["KnownWords"].tolist()[-3:] == [2, 1, 0]


def test_listed_counts_the_pets_of_the_same_rescuer(listings):
    frame = listings.head(3).assign(RescuerID=["a", "b", "a"])
    assert r.features(frame)["Listed"].tolist() == [2, 1, 2]


def test_the_exported_photo_model_gives_the_same_risk(listings):
    small = np.random.default_rng(0).normal(size=(len(listings), 64)).astype("float32")
    model = r.export_photo(listings, small)  # checks the gap itself
    assert (len(model["mean"]), len(model["axes"]), len(model["axes"][0]), len(model["trees"])) == (64, 24, 64, r.ROUNDS["app"])


def test_photos_become_a_normalised_square():
    from PIL import Image
    for size in ((500, 333), (224, 900), (100, 100)):
        x = r.prepare_small(Image.new("RGB", size, "white"))
        assert x.shape == (3, 224, 224) and np.allclose(x[0], (1 - r.CLIP_MEAN[0]) / r.CLIP_STD[0], atol=1e-5)
