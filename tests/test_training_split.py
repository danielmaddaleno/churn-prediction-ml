"""Regression tests for how train.py splits the data.

Two things used to leak the test set into training: the feature transformer
was fit on the whole frame before the split, and early stopping watched the
test set as its eval_set, so the reported AUC was scored on the same rows
that chose the boosting round. Early stopping now only picks the round count,
on its own validation slice, and the shipped model refits on every training
row with that count rather than on the fit slice alone.
"""

import sys
from pathlib import Path

import mlflow
import numpy as np
import pytest
import yaml
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from make_sample_data import generate_churn_data  # noqa: E402

import train as train_module  # noqa: E402

NUMERICAL = ["tenure", "monthly_charges", "total_charges", "num_support_tickets", "avg_monthly_usage"]
CATEGORICAL = ["contract_type", "payment_method"]
TEST_SIZE = 0.25
RANDOM_STATE = 42


@pytest.fixture
def early_stopping_config(tmp_path):
    """A config small enough to train in seconds, with early stopping on."""
    config = {
        "model": {
            "name": "xgboost_churn_test",
            "type": "xgboost",
            "params": {
                "n_estimators": 30,
                "max_depth": 3,
                "learning_rate": 0.1,
                "eval_metric": "auc",
                "early_stopping_rounds": 5,
            },
        },
        "features": {"numerical": NUMERICAL, "categorical": CATEGORICAL, "target": "churn"},
        "training": {
            "test_size": TEST_SIZE,
            "validation_size": 0.2,
            "random_state": RANDOM_STATE,
            "cv_folds": 3,
            "optimize": False,
            "n_trials": 1,
        },
        "mlflow": {
            "experiment_name": "test_churn_split",
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(config))
    return config_path


def _expected_split(df):
    """Reproduce train.py's split to get the rows it must keep for testing."""
    X = df[NUMERICAL + CATEGORICAL]
    y = df["churn"].astype(int)
    X_train_raw, X_test_raw, _, _ = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    return X_train_raw, X_test_raw


def test_early_stopping_never_sees_the_test_rows(tmp_path, early_stopping_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=300, seed=3)
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)

    fit_calls = []
    real_cls = train_module.XGBClassifier

    class SpyXGBClassifier(real_cls):
        def fit(self, X, y, **kwargs):
            fit_calls.append({"X": X, "eval_set": kwargs.get("eval_set")})
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(train_module, "XGBClassifier", SpyXGBClassifier)
    train_module.train(str(early_stopping_config), str(data_path), "xgboost_churn_split_test")

    X_train_raw, X_test_raw = _expected_split(df)
    held_out = set(X_test_raw.index)
    train_rows = set(X_train_raw.index)

    # One fit searches for the boosting round on a held-out validation slice;
    # the shipped model then refits on every training row with that round count.
    search = [c for c in fit_calls if c["eval_set"] is not None]
    refit = [c for c in fit_calls if c["eval_set"] is None]
    assert len(search) == 1, "early stopping was configured but no eval_set fit was made"
    assert len(refit) == 1, "the final model should refit once without early stopping"

    fit_rows = set(search[0]["X"].index)
    eval_rows = set(search[0]["eval_set"][0][0].index)
    assert not fit_rows & held_out
    assert not eval_rows & held_out
    assert eval_rows.isdisjoint(fit_rows)
    assert fit_rows | eval_rows == train_rows

    # The model that ships trains on every training row, none from the test split.
    refit_rows = set(refit[0]["X"].index)
    assert refit_rows == train_rows


def test_transformer_is_fit_on_training_rows_only(tmp_path, early_stopping_config, monkeypatch):
    """The scaler inside the registered pipeline must carry the training rows'
    statistics. Fitting before the split gives it the whole dataset's."""
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=300, seed=3)
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)

    model_name = "xgboost_churn_scaler_test"
    train_module.train(str(early_stopping_config), str(data_path), model_name)

    mlflow.set_tracking_uri(yaml.safe_load(early_stopping_config.read_text())["mlflow"]["tracking_uri"])
    pipeline = mlflow.sklearn.load_model(f"models:/{model_name}/latest")
    scaler = pipeline.named_steps["features"].scaler

    X_train_raw, _ = _expected_split(df)
    assert np.allclose(scaler.mean_, X_train_raw[NUMERICAL].mean().to_numpy())
    assert not np.allclose(scaler.mean_, df[NUMERICAL].mean().to_numpy())


def test_train_refuses_duplicate_customer_ids(tmp_path, early_stopping_config, monkeypatch):
    """A duplicated id puts the same customer on both sides of the split.
    validate_schema already flagged it; train.py has to act on that."""
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=200, seed=4)
    df.loc[df.index[1], "customer_id"] = df.loc[df.index[0], "customer_id"]
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)

    with pytest.raises(ValueError, match="failed schema validation"):
        train_module.train(str(early_stopping_config), str(data_path), "xgboost_churn_dup_test")
