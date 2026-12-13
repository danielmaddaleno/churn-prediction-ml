"""Optional probability calibration for the churn model.

scale_pos_weight lifts recall on the imbalanced target but inflates the
predicted probabilities, so churn_probability and the risk tiers read higher
than the real churn rate even though the ranking (ROC-AUC) is fine. Turning on
`calibration` fits a calibrator on a held-out slice that reshapes those scores
back onto the probability scale without retraining the trees, and explain.py
still reaches the trees underneath for SHAP.
"""

import sys
from pathlib import Path

import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from make_sample_data import generate_churn_data  # noqa: E402

import explain as explain_module  # noqa: E402
import predict as predict_module  # noqa: E402
import train as train_module  # noqa: E402

NUMERICAL = ["tenure", "monthly_charges", "total_charges", "num_support_tickets", "avg_monthly_usage"]
CATEGORICAL = ["contract_type", "payment_method"]


def _config(tmp_path, calibration=None):
    config = {
        "model": {
            "name": "xgboost_churn_cal_test",
            "type": "xgboost",
            "params": {"n_estimators": 80, "max_depth": 4, "learning_rate": 0.1, "eval_metric": "logloss"},
        },
        "features": {"numerical": NUMERICAL, "categorical": CATEGORICAL, "target": "churn"},
        "training": {
            "test_size": 0.25,
            "random_state": 42,
            "cv_folds": 3,
            "optimize": False,
            "n_trials": 1,
            "calibration": calibration,
            "calibration_size": 0.25,
        },
        "mlflow": {
            "experiment_name": "test_churn_calibration",
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(config))
    return config_path


def _holdout(df):
    """The test rows train.py splits off first, held out of model and calibrator."""
    X = df[NUMERICAL + CATEGORICAL]
    y = df["churn"].astype(int)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    return X_test, y_test


def test_calibrate_model_freezes_the_trees_instead_of_refitting():
    """The calibrator must reshape probabilities on top of the trained trees,
    not train new ones: the model it wraps comes back the same object."""
    df = generate_churn_data(n_rows=300, seed=5)
    X = df[NUMERICAL + CATEGORICAL].copy()
    for col in CATEGORICAL:
        X[col] = X[col].astype("category").cat.codes
    y = df["churn"].astype(int)

    model = XGBClassifier(n_estimators=40, max_depth=3, eval_metric="logloss", random_state=42).fit(X, y)
    calibrated = train_module.calibrate_model(model, X, y, "sigmoid")

    assert isinstance(calibrated, CalibratedClassifierCV)
    inner = calibrated.calibrated_classifiers_[0].estimator
    assert isinstance(inner, FrozenEstimator)
    assert inner.estimator is model


def test_calibration_pulls_probabilities_onto_the_real_churn_rate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config_path = _config(tmp_path, calibration="isotonic")

    df = generate_churn_data(n_rows=800, seed=3)
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)

    model_name = "xgboost_churn_calibrated"
    train_module.train(str(config_path), str(data_path), model_name)

    pipeline = predict_module.load_registered_model(f"models:/{model_name}/latest")
    assert isinstance(pipeline.steps[-1][1], CalibratedClassifierCV)

    X_test, y_test = _holdout(df)
    true_rate = y_test.mean()

    # Calibrated scores straight off the registered pipeline.
    cal_prob = pipeline.predict_proba(X_test)[:, 1]
    # Raw scores from the frozen trees underneath, same transform, same rows.
    transformer = pipeline.steps[0][1]
    raw_tree = explain_module._tree_estimator(pipeline.steps[-1][1])
    raw_prob = raw_tree.predict_proba(transformer.transform(X_test))[:, 1]

    # scale_pos_weight inflates the raw mean above the real churn rate; the
    # calibrated mean lands closer to it.
    assert raw_prob.mean() > true_rate
    assert abs(cal_prob.mean() - true_rate) < abs(raw_prob.mean() - true_rate)

    # Calibration reshapes the scores monotonically, so the ranking is intact.
    assert abs(roc_auc_score(y_test, cal_prob) - roc_auc_score(y_test, raw_prob)) < 0.02


def test_explain_runs_against_a_calibrated_model(tmp_path, monkeypatch):
    """explain.py must reach the trees under the calibrator, or TreeExplainer
    rejects the CalibratedClassifierCV the pipeline now ends in."""
    monkeypatch.chdir(tmp_path)
    config_path = _config(tmp_path, calibration="sigmoid")

    df = generate_churn_data(n_rows=400, seed=9)
    data_path = tmp_path / "churn_data.csv"
    df.to_csv(data_path, index=False)

    model_name = "xgboost_churn_calibrated_explain"
    train_module.train(str(config_path), str(data_path), model_name)

    result = explain_module.main(
        [
            "--input",
            str(data_path),
            "--config",
            str(config_path),
            "--model-uri",
            f"models:/{model_name}/latest",
            "--output",
            str(tmp_path / "shap_summary.png"),
            "--row",
            "0",
        ]
    )
    assert (tmp_path / "shap_summary.png").exists()
    assert set(result["feature_impacts"]) >= set(NUMERICAL)
