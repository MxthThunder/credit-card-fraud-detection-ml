import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import app as api
import train


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 30))
    y = np.zeros(3000, dtype=int)
    y[:60] = 1
    X[:60, 1:6] -= 3
    return X, y


@pytest.fixture(scope="module")
def client(data):
    model = train.build_pipeline(LogisticRegression(max_iter=500)).fit(*data)
    return api.create_app({"pipeline": model, "threshold": 0.5, "name": "test"}).test_client()


def test_columns_are_in_the_same_order_in_both_files():
    assert api.FEATURES == train.FEATURES


def test_duplicates_are_dropped(tmp_path):
    row = {name: 1.0 for name in train.FEATURES}
    pd.DataFrame([{**row, "Class": 0}] * 3 + [{**row, "Time": 2.0, "Class": 1}]).to_csv(tmp_path / "d.csv", index=False)
    X, y = train.load_data(tmp_path / "d.csv")
    assert X.shape == (2, 30) and sorted(y) == [0, 1]


def test_missing_columns_are_reported(tmp_path):
    pd.DataFrame({"Time": [1]}).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        train.load_data(tmp_path / "d.csv")


def test_scaler_and_smote_only_see_training_rows(data):
    X, y = data
    model = train.build_pipeline(LogisticRegression(max_iter=500)).fit(X[::2], y[::2])
    scaler = model.named_steps["scale"].named_transformers_["scale"]
    assert scaler.n_samples_seen_ == len(X[::2])
    assert len(model.predict_proba(X[1::2])) == len(X[1::2])  # SMOTE adds nothing at prediction time


def test_threshold_gives_the_best_f1():
    y, s = np.array([0, 0, 0, 1, 1]), np.array([.1, .2, .6, .7, .9])
    assert train.best_f1_threshold(y, s) == pytest.approx(.7)


def test_single_and_batch_agree(client, data):
    rows = data[0][[0, 1, 500, 501]].tolist()
    batch = client.post("/batch_predict", json={"records": rows}).get_json()
    single = [client.post("/predict", json={"features": r}).get_json()["fraud_score"] for r in rows]
    assert [r["fraud_score"] for r in batch["results"]] == single
    assert batch["total"] == 4 and batch["fraud_detected"] == 2


@pytest.mark.parametrize("payload", [None, [], {}, {"features": [1, 2]}, {"features": ["x"] * 30},
                                     {"features": [None] * 30}, {"features": "1" * 30}])
def test_bad_input_gets_a_clear_400(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400 and response.get_json()["error"]


def test_no_model_gives_503(tmp_path):
    empty = api.create_app(model_dir=tmp_path).test_client()
    assert empty.post("/predict", json={"features": [0] * 30}).status_code == 503
    assert empty.get("/health").get_json() == {"status": "ok", "model_loaded": False}
