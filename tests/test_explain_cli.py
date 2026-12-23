"""Tests for the explain.py command-line entry point.

explain.py shipped three SHAP helpers but no way to run them; train.py and
predict.py both had a CLI and a Makefile target and this module did not. The
entry point loads the registered pipeline and the same raw feature columns
predict.py scores, so these tests train a tiny model, register it, then drive
the CLI the way `make explain` does.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from make_sample_data import generate_churn_data  # noqa: E402

import explain as explain_module  # noqa: E402
import train as train_module  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent

NUMERICAL = ["tenure", "monthly_charges", "total_charges", "num_support_tickets", "avg_monthly_usage"]
CATEGORICAL = ["contract_type", "payment_method"]
ENGINEERED = ["lifetime_value", "tenure_bucket", "ticket_rate"]


def _train_tiny_model(tmp_path, tiny_config, model_name):
    df = generate_churn_data(n_rows=200, seed=1)
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)
    train_module.train(str(tiny_config), str(data_path), model_name)
    return data_path


def test_cli_writes_global_summary_without_a_row(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_path = _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_global")

    output_path = tmp_path / "summary.png"
    result = explain_module.main(
        [
            "--input",
            str(data_path),
            "--config",
            str(tiny_config),
            "--model-uri",
            "models:/xgboost_churn_cli_global/latest",
            "--output",
            str(output_path),
        ]
    )

    assert result is None
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_cli_returns_a_local_explanation_for_a_row(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_path = _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_local")

    output_path = tmp_path / "summary.png"
    result = explain_module.main(
        [
            "--input",
            str(data_path),
            "--config",
            str(tiny_config),
            "--model-uri",
            "models:/xgboost_churn_cli_local/latest",
            "--output",
            str(output_path),
            "--row",
            "0",
        ]
    )

    assert output_path.exists()
    assert set(result) == {"index", "base_value", "feature_impacts", "top_drivers"}
    assert set(result["feature_impacts"]) == set(NUMERICAL + CATEGORICAL + ENGINEERED)
    assert len(result["top_drivers"]) == 5


def test_cli_returns_cohort_drivers(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_path = _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_cohort")

    result = explain_module.main(
        [
            "--input",
            str(data_path),
            "--config",
            str(tiny_config),
            "--model-uri",
            "models:/xgboost_churn_cli_cohort/latest",
            "--output",
            str(tmp_path / "summary.png"),
            "--cohort",
            "tenure < 24",
        ]
    )

    assert list(result.columns) == ["mean_abs_shap", "mean_shap"]
    assert set(result.index) == set(NUMERICAL + CATEGORICAL + ENGINEERED)
    assert (result["mean_abs_shap"] >= 0).all()
    assert result["mean_abs_shap"].is_monotonic_decreasing
    assert (result["mean_shap"].abs() <= result["mean_abs_shap"] + 1e-9).all()


def test_cli_empty_cohort_raises(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_path = _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_cohort_empty")

    with pytest.raises(ValueError, match="selected 0 rows"):
        explain_module.main(
            [
                "--input",
                str(data_path),
                "--config",
                str(tiny_config),
                "--model-uri",
                "models:/xgboost_churn_cli_cohort_empty/latest",
                "--output",
                str(tmp_path / "summary.png"),
                "--cohort",
                "tenure > 100000",
            ]
        )


def test_cli_rejects_a_non_boolean_cohort_filter(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data_path = _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_cohort_bad")

    with pytest.raises(ValueError, match="boolean condition"):
        explain_module.main(
            [
                "--input",
                str(data_path),
                "--config",
                str(tiny_config),
                "--model-uri",
                "models:/xgboost_churn_cli_cohort_bad/latest",
                "--output",
                str(tmp_path / "summary.png"),
                "--cohort",
                "tenure",
            ]
        )


def test_cli_names_a_missing_feature_column(tmp_path, tiny_config, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_missing")

    short = generate_churn_data(n_rows=20, seed=2).drop(columns=["avg_monthly_usage"])
    short_path = tmp_path / "short.csv"
    short.to_csv(short_path, index=False)

    with pytest.raises(ValueError, match="avg_monthly_usage"):
        explain_module.main(
            [
                "--input",
                str(short_path),
                "--config",
                str(tiny_config),
                "--model-uri",
                "models:/xgboost_churn_cli_missing/latest",
                "--output",
                str(tmp_path / "summary.png"),
            ]
        )


def test_cli_prints_the_cohort_drivers_it_computes(tmp_path, tiny_config, monkeypatch):
    """`make explain-cohort` runs explain.py as a script, and the segment's
    driver table is the whole output. It reaches the console only through
    logger.info, which the script never gave the root logger a handler for, so
    the command ran to completion and printed nothing. Only invoking the entry
    point as a subprocess exercises that path; main() called in-process does
    not configure the script's logging."""
    monkeypatch.chdir(tmp_path)
    data_path = _train_tiny_model(tmp_path, tiny_config, "xgboost_churn_cli_cohort_logs")

    tracking_uri = yaml.safe_load(tiny_config.read_text())["mlflow"]["tracking_uri"]
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
        "MLFLOW_TRACKING_URI": tracking_uri,
    }
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "explain.py"),
            "--config",
            str(tiny_config),
            "--input",
            str(data_path),
            "--model-uri",
            "models:/xgboost_churn_cli_cohort_logs/latest",
            "--output",
            str(tmp_path / "summary.png"),
            "--cohort",
            "tenure < 12",
        ],
        capture_output=True,
        text=True,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    console = result.stdout + result.stderr
    assert "churn drivers" in console
    assert "mean_abs_shap" in console
