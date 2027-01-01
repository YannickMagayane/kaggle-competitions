"""Checks on made-up listings: no competition data is needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kernel_models"))
import train as t


@pytest.fixture
def listings():
    rng, n = np.random.default_rng(0), 1500
    frame = pd.DataFrame({
        "id": range(n), "city": rng.choice(["paris", "rome"], n), "day_type": rng.choice(t.LEVELS["day_type"], n),
        "room_type": rng.choice(t.LEVELS["room_type"], n), "person_capacity": rng.integers(2, 7, n),
        "host_is_superhost": 0, "multi": 0, "biz": 1, "cleanliness_rating": 9, "guest_satisfaction_overall": 95,
        "bedrooms": rng.integers(0, 4, n), "dist": rng.random(n) * 5, "metro_dist": rng.random(n),
        "attr_index_norm": rng.random(n) * 100, "rest_index_norm": rng.random(n) * 100,
        "lng": 2.3 + rng.integers(0, 20, n) / 100, "lat": 48.8 + rng.integers(0, 10, n) / 100})
    frame["price"] = np.exp(4 + 0.3 * frame["person_capacity"] + rng.normal(0, 0.2, n))
    return frame


def prepare(frame):
    return t.features(frame, frame.groupby("city")[["lng", "lat"]].median()), t.place_keys(frame)


def test_features_do_not_use_the_price(listings):
    a, b = prepare(listings)[0], prepare(listings.assign(price=1.0))[0]
    pd.testing.assert_frame_equal(a, b)
    assert "price" not in a and "id" not in a and not a.isna().any().any()


def test_validation_prices_do_not_reach_the_encodings(listings):
    X, K = prepare(listings)
    y, tr, va = listings["price"].to_numpy(), np.arange(1200), np.arange(1200, 1500)
    changed = y.copy()
    changed[va] *= 50
    (A, (B,)), (A2, (B2,)) = (t.fold_frames(X, K, p, tr, [(X.iloc[va], K.iloc[va])]) for p in (y, changed))
    pd.testing.assert_frame_equal(A, A2)
    pd.testing.assert_frame_equal(B, B2)


def test_a_training_row_does_not_see_its_own_price(listings):
    X, K = prepare(listings)
    y, tr = listings["price"].to_numpy(), np.arange(1500)
    K["point"] = [f"alone{i}" for i in tr]  # every row is alone at its place: nothing can be known about it
    A, _ = t.fold_frames(X, K, y, tr, [])
    assert (A["te_point"] == 0).all() and (A["n_point"] == 0).all()
    assert list(A.index) == list(X.index)


def test_cross_validation_beats_the_mean(listings):
    X, K = prepare(listings)
    y = listings["price"].to_numpy()
    T, KT = X.iloc[:100].set_axis(range(1500, 1600)), K.iloc[:100].set_axis(range(1500, 1600))
    models = {"log": (t.lightgbm_model("regression", 60, 7), 0, True), "price": (t.lightgbm_model("tweedie", 60, 7), 1, False)}
    preds = t.cross_validate(models, X, K, y, T, KT)
    P = np.stack([preds[m][0] for m in models], 1)
    oof, w = t.blend(P, y)
    assert (w >= 0).all() and np.isfinite(preds["log"][1]).all()
    assert t.rmse(y, oof) < 0.8 * y.std()


@pytest.mark.parametrize("power", [0, 0.25, 0.5, 1])
def test_prices_survive_the_round_trip(power):
    y = np.array([30.0, 200.0, 5000.0])
    np.testing.assert_allclose(t.to_price(t.transform(y, power), power), y)


def test_the_network_learns(listings):
    pytest.importorskip("torch")
    X = prepare(listings)[0]
    y = np.log(listings["price"].to_numpy())
    p, = t.network(epochs=15, seeds=1, width=64)(X.iloc[:1200], y[:1200], [X.iloc[1200:]])
    assert t.rmse(y[1200:], p) < 0.8 * y.std()


def test_several_seeds_are_averaged():
    a, b = t.seed_mean(lambda seed: [np.full(3, seed), np.full(2, 10.0 * seed)], 3)
    assert a.tolist() == [1, 1, 1] and b.tolist() == [10, 10]
