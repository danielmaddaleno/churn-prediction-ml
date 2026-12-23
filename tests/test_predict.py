"""Tests for how predict.py picks the feature columns it sends to the model.

It used to take every column of the input CSV except customer_id and churn.
An export carrying one extra column then reached xgboost, which failed with
a message about DMatrix dtypes instead of about the file.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from make_sample_data import generate_churn_data  # noqa: E402

import predict as predict_module  # noqa: E402
import train as train_module  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_feature_columns_come_from_the_config(tiny_config):
    assert predict_module.feature_columns(str(tiny_config)) == [
        "tenure",
        "monthly_charges",
        "total_charges",
        "num_support_tickets",
        "avg_monthly_usage",
        "contract_type",
        "payment_method",
    ]


def test_extra_input_column_is_ignored(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=200, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_extra_col"
    train_module.train(str(tiny_config), str(train_path), model_name)

    # Same rows plus a column the model was never trained on.
    df["signup_channel"] = "web"
    scoring_path = tmp_path / "scoring.csv"
    df.to_csv(scoring_path, index=False)

    output_path = tmp_path / "predictions.csv"
    results = predict_module.predict(
        str(scoring_path), str(output_path), model_uri=f"models:/{model_name}/latest", config_path=str(tiny_config)
    )

    assert len(results) == len(df)
    assert results["churn_probability"].between(0, 1).all()


def test_scores_input_without_churn_column(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=200, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_no_label"
    train_module.train(str(tiny_config), str(train_path), model_name)

    # New customers to score: the churn label is unknown, so the CSV omits it.
    scoring = df.drop(columns=["churn"])
    scoring_path = tmp_path / "scoring.csv"
    scoring.to_csv(scoring_path, index=False)

    output_path = tmp_path / "predictions.csv"
    results = predict_module.predict(
        str(scoring_path), str(output_path), model_uri=f"models:/{model_name}/latest", config_path=str(tiny_config)
    )

    assert len(results) == len(scoring)
    assert results["churn_probability"].between(0, 1).all()


def test_missing_feature_column_names_the_column(tmp_path, tiny_config):
    df = generate_churn_data(n_rows=20, seed=1).drop(columns=["avg_monthly_usage"])
    scoring_path = tmp_path / "scoring.csv"
    df.to_csv(scoring_path, index=False)

    with pytest.raises(ValueError, match="avg_monthly_usage"):
        predict_module.predict(
            str(scoring_path), str(tmp_path / "out.csv"), model_uri="models:/nope/latest", config_path=str(tiny_config)
        )


def test_threshold_sets_the_churn_label_from_the_probability(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=300, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_threshold"
    train_module.train(str(tiny_config), str(train_path), model_name)

    scoring_path = tmp_path / "scoring.csv"
    df.drop(columns=["churn"]).to_csv(scoring_path, index=False)
    model_uri = f"models:/{model_name}/latest"

    low = predict_module.predict(
        str(scoring_path), str(tmp_path / "low.csv"), model_uri=model_uri, config_path=str(tiny_config), threshold=0.2
    )
    high = predict_module.predict(
        str(scoring_path), str(tmp_path / "high.csv"), model_uri=model_uri, config_path=str(tiny_config), threshold=0.8
    )

    # The label is exactly the probability compared against the threshold.
    assert (low["churn_prediction"] == (low["churn_probability"] >= 0.2).astype(int)).all()
    assert (high["churn_prediction"] == (high["churn_probability"] >= 0.8).astype(int)).all()
    # A lower cutoff can only flag more churners, never fewer, on the same rows.
    assert low["churn_prediction"].sum() >= high["churn_prediction"].sum()


def test_threshold_out_of_range_is_rejected(tmp_path, tiny_config):
    scoring_path = tmp_path / "scoring.csv"
    generate_churn_data(n_rows=10, seed=1).to_csv(scoring_path, index=False)

    with pytest.raises(ValueError, match="threshold must be between 0 and 1"):
        predict_module.predict(
            str(scoring_path),
            str(tmp_path / "out.csv"),
            model_uri="models:/nope/latest",
            config_path=str(tiny_config),
            threshold=1.5,
        )


def test_backtest_metrics_scores_a_labelled_holdout(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=300, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_backtest"
    train_module.train(str(tiny_config), str(train_path), model_name)

    # Score a CSV that still carries the churn column: that is a backtest.
    scoring_path = tmp_path / "scoring.csv"
    df.to_csv(scoring_path, index=False)

    results = predict_module.predict(
        str(scoring_path),
        str(tmp_path / "out.csv"),
        model_uri=f"models:/{model_name}/latest",
        config_path=str(tiny_config),
    )

    metrics = results.attrs["metrics"]
    assert metrics["n_scored"] == len(df)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert "precision" in metrics["classification_report"]


def test_backtest_skipped_when_input_has_no_label(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=200, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_no_backtest"
    train_module.train(str(tiny_config), str(train_path), model_name)

    scoring_path = tmp_path / "scoring.csv"
    df.drop(columns=["churn"]).to_csv(scoring_path, index=False)

    results = predict_module.predict(
        str(scoring_path),
        str(tmp_path / "out.csv"),
        model_uri=f"models:/{model_name}/latest",
        config_path=str(tiny_config),
    )

    assert "metrics" not in results.attrs


def test_backtest_metrics_rank_a_perfect_split():
    y_true = pd.Series([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    predictions = np.array([0, 0, 1, 1])

    metrics = predict_module.backtest_metrics(y_true, probabilities, predictions)

    assert metrics is not None
    assert metrics["n_scored"] == 4
    assert metrics["roc_auc"] == 1.0


def test_backtest_metrics_drop_unlabelled_rows_and_skip_a_single_class():
    # Two rows carry no label and are left out; the labelled rows are all one
    # class, so there is a report but ROC-AUC cannot rank it.
    y_true = pd.Series([1.0, 1.0, np.nan, np.nan])
    probabilities = np.array([0.7, 0.6, 0.4, 0.3])
    predictions = np.array([1, 1, 0, 0])

    metrics = predict_module.backtest_metrics(y_true, probabilities, predictions)

    assert metrics is not None
    assert metrics["n_scored"] == 2
    assert "roc_auc" not in metrics


def test_backtest_metrics_return_none_without_usable_labels():
    y_true = pd.Series([np.nan, np.nan, np.nan])
    probabilities = np.array([0.5, 0.5, 0.5])
    predictions = np.array([1, 1, 1])

    assert predict_module.backtest_metrics(y_true, probabilities, predictions) is None


def test_threshold_sweep_values_match_a_hand_counted_grid():
    # Four churners (0.9, 0.7, 0.55, 0.2) and four stayers (0.6, 0.4, 0.3, 0.1).
    y_true = pd.Series([1, 1, 1, 1, 0, 0, 0, 0])
    probabilities = np.array([0.9, 0.7, 0.55, 0.2, 0.6, 0.4, 0.3, 0.1])

    sweep = predict_module.threshold_sweep(y_true, probabilities, thresholds=[0.5])

    # At 0.5 the flagged set is {0.9, 0.7, 0.55 (churn), 0.6 (stayer)}: 3 of 4
    # churners caught, 1 false positive, so precision 3/4 and recall 3/4.
    row = sweep.loc[0.5]
    assert row["n_flagged"] == 4
    assert row["precision"] == pytest.approx(0.75)
    assert row["recall"] == pytest.approx(0.75)


def test_threshold_sweep_trades_recall_for_precision():
    y_true = pd.Series([1, 1, 1, 1, 0, 0, 0, 0])
    probabilities = np.array([0.9, 0.7, 0.55, 0.2, 0.6, 0.4, 0.3, 0.1])

    sweep = predict_module.threshold_sweep(y_true, probabilities)

    # Dropping the cutoff can only flag more customers and catch more churners.
    assert sweep["n_flagged"].is_monotonic_decreasing
    assert sweep["recall"].is_monotonic_decreasing


def test_threshold_sweep_returns_none_for_a_single_class():
    y_true = pd.Series([1, 1, 1])
    probabilities = np.array([0.9, 0.8, 0.7])

    assert predict_module.threshold_sweep(y_true, probabilities) is None


def test_backtest_attaches_a_threshold_sweep(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=300, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_sweep"
    train_module.train(str(tiny_config), str(train_path), model_name)

    scoring_path = tmp_path / "scoring.csv"
    df.to_csv(scoring_path, index=False)

    results = predict_module.predict(
        str(scoring_path),
        str(tmp_path / "out.csv"),
        model_uri=f"models:/{model_name}/latest",
        config_path=str(tiny_config),
    )

    sweep = results.attrs["metrics"]["threshold_sweep"]
    assert list(sweep.columns) == ["precision", "recall", "f1", "n_flagged"]
    assert sweep["recall"].is_monotonic_decreasing


def test_metrics_output_writes_the_backtest_as_json(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=300, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_metrics_json"
    train_module.train(str(tiny_config), str(train_path), model_name)

    scoring_path = tmp_path / "scoring.csv"
    df.to_csv(scoring_path, index=False)

    metrics_path = tmp_path / "metrics.json"
    predict_module.predict(
        str(scoring_path),
        str(tmp_path / "out.csv"),
        model_uri=f"models:/{model_name}/latest",
        config_path=str(tiny_config),
        threshold=0.4,
        metrics_output=str(metrics_path),
    )

    payload = json.loads(metrics_path.read_text())
    assert payload["threshold"] == 0.4
    assert payload["n_scored"] == len(df)
    assert 0.0 <= payload["roc_auc"] <= 1.0
    assert "precision" in payload["classification_report"]
    # The sweep survives the round trip as a list of per-threshold records, the
    # DataFrame flattened so json.dump can write it.
    sweep = payload["threshold_sweep"]
    assert isinstance(sweep, list)
    assert {"threshold", "precision", "recall", "f1", "n_flagged"} <= sweep[0].keys()


def test_metrics_output_skipped_when_input_has_no_label(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=200, seed=1)
    train_path = tmp_path / "train.csv"
    df.to_csv(train_path, index=False)

    model_name = "xgboost_churn_metrics_nolabel"
    train_module.train(str(tiny_config), str(train_path), model_name)

    scoring_path = tmp_path / "scoring.csv"
    df.drop(columns=["churn"]).to_csv(scoring_path, index=False)

    metrics_path = tmp_path / "metrics.json"
    predict_module.predict(
        str(scoring_path),
        str(tmp_path / "out.csv"),
        model_uri=f"models:/{model_name}/latest",
        config_path=str(tiny_config),
        metrics_output=str(metrics_path),
    )

    # No label means no backtest, so there is nothing to write and no stray file.
    assert not metrics_path.exists()


def test_cli_prints_the_backtest_it_reports(tmp_path, tiny_config, monkeypatch):
    """Running predict.py as a script (how `make eval` and the README invoke it)
    must put its results on the console.

    The backtest ROC-AUC, the risk distribution and the threshold sweep all go
    through logger.info. The script left the root logger unconfigured, so at the
    default WARNING level every one of those records was discarded and the
    command printed nothing. Driving the entry point through a subprocess is the
    only path that catches that: calling predict() directly, as the other tests
    do, never touches the script's logging setup.
    """
    monkeypatch.chdir(tmp_path)

    df = generate_churn_data(n_rows=200, seed=1)
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)

    model_name = "xgboost_churn_cli_logs"
    train_module.train(str(tiny_config), str(data_path), model_name)

    tracking_uri = yaml.safe_load(tiny_config.read_text())["mlflow"]["tracking_uri"]
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "MLFLOW_TRACKING_URI": tracking_uri,
    }
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "predict.py"),
            "--config",
            str(tiny_config),
            "--input",
            str(data_path),
            "--output",
            str(tmp_path / "predictions.csv"),
            "--model-uri",
            f"models:/{model_name}/latest",
        ],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    console = result.stdout + result.stderr
    assert "Risk distribution" in console
    assert "Backtest ROC-AUC" in console
    assert "precision/recall by threshold" in console
