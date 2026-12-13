"""Training pipeline with MLflow tracking and Optuna tuning."""

import argparse
import logging

import mlflow
import mlflow.sklearn
import optuna
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data_loader import load_data, validate_schema
from feature_engineering import ChurnFeatureTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    with open(path) as f:
        config: dict = yaml.safe_load(f)
    return config


def objective(
    trial,
    X_train_raw,
    y_train,
    numerical_cols: list[str],
    categorical_cols: list[str],
    cv_folds: int,
    scale_pos_weight: float | None = None,
) -> float:
    """Optuna objective for XGBoost hyperparameter tuning.

    Cross-validates on the raw training columns with the feature transform
    inside the pipeline, so StandardScaler and the label encoders refit on each
    fold's training rows alone. Scoring pre-transformed features would fit them
    once on the whole training set, and every fold's validation rows would then
    reach the model through a scaler and encoders that had already seen them,
    lifting the tuning score above what the chosen params actually earn.
    """
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
    }

    # Weight the churn class the same way the final model will, so tuning scores
    # the model that ships rather than an unweighted stand-in and does not pick
    # params that only look good without the reweighting. A config-pinned weight
    # is passed in; without one, fall back to the training split's ratio.
    pos_weight = scale_pos_weight if scale_pos_weight is not None else positive_class_weight(y_train)

    pipeline = Pipeline(
        [
            ("features", ChurnFeatureTransformer(numerical_cols=numerical_cols, categorical_cols=categorical_cols)),
            ("model", XGBClassifier(**params, eval_metric="auc", random_state=42, scale_pos_weight=pos_weight)),
        ]
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_train_raw, y_train, cv=cv, scoring="roc_auc")
    return float(scores.mean())


def positive_class_weight(y_train) -> float:
    """scale_pos_weight for XGBoost from the training split's class balance.

    Churn runs about three non-churners per churner here. XGBoost weights the
    classes equally by default, so it favours the majority and under-detects
    the churners the model exists to flag. n_neg / n_pos is XGBoost's documented
    counterweight; 1.0 (a no-op) when either class is absent.
    """
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 1.0
    return n_neg / n_pos


def resolve_scale_pos_weight(configured, y_train) -> float:
    """Pick the scale_pos_weight to train with: the config value if pinned.

    The imbalance correction is a class-weight decision, independent of which
    hyperparameters tuning settles on. Reading it only in the fixed-param path
    meant `optimize: true` dropped a value pinned under model.params and fell
    back to the computed ratio in both the Optuna objective and the final fit,
    so pinning 1 to switch reweighting off did nothing once tuning was on.
    """
    if configured is not None:
        return float(configured)
    return positive_class_weight(y_train)


def calibrate_model(model, X_cal, y_cal, method: str) -> CalibratedClassifierCV:
    """Fit a post-hoc probability calibrator on a held-out slice.

    scale_pos_weight buys recall by upweighting the churn class, but it pushes
    the model's predicted probabilities above the real churn rate: the mean
    predicted probability lands well over the base rate and the "high risk"
    cut-offs fire on customers whose true churn is far lower. The ranking is
    unharmed (ROC-AUC barely moves), so what suffers is churn_probability and
    the risk tiers, which read the probability as a probability.

    The model is frozen first, so calibration only learns the probability map
    on the calibration slice and never refits or alters the trained trees.
    ``method`` is "isotonic" (non-parametric, needs more rows) or "sigmoid"
    (Platt scaling, steadier on small calibration sets).
    """
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    calibrated.fit(X_cal, y_cal)
    return calibrated


def build_study(random_state: int) -> optuna.Study:
    """Create the tuning study with a seeded sampler.

    The split, the CV folds and the classifier all run off random_state, but
    optuna.create_study defaults to a sampler that seeds itself from entropy,
    so repeated `optimize: true` runs sampled different params and landed on
    different best params from the same data. Seed the sampler off the same
    random_state so tuning is reproducible like the rest of the pipeline.
    """
    sampler = optuna.samplers.TPESampler(seed=random_state)
    return optuna.create_study(direction="maximize", sampler=sampler)


def train(config_path: str, input_path: str, model_name: str = "xgboost_churn"):
    """Run the full training pipeline."""
    config = load_config(config_path)
    cfg_model = config["model"]
    cfg_feat = config["features"]
    cfg_train = config["training"]
    cfg_mlflow = config["mlflow"]

    # Setup MLflow
    mlflow.set_tracking_uri(cfg_mlflow["tracking_uri"])
    mlflow.set_experiment(cfg_mlflow["experiment_name"])

    # Load data
    df = load_data(input_path)
    if not validate_schema(df):
        raise ValueError(f"{input_path} failed schema validation, see the warnings above")

    # Split features and target
    feature_cols = cfg_feat["numerical"] + cfg_feat["categorical"]
    X = df[feature_cols]
    y = df[cfg_feat["target"]].astype(int)

    # Split before fitting the transformer. Fitting it on the whole frame
    # leaks the test rows into the scaler means and the encoder classes, so
    # the reported AUC comes out higher than the model would score on data
    # it has never seen.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg_train["test_size"],
        random_state=cfg_train["random_state"],
        stratify=y,
    )

    # Calibration, when on, needs a slice the final model never trains on, so
    # hold one out of the training rows before anything is fit. Off (the
    # default), the model trains on every training row as before.
    calibration = cfg_train.get("calibration")
    if calibration:
        X_model_raw, X_cal_raw, y_model, y_cal = train_test_split(
            X_train_raw,
            y_train,
            test_size=cfg_train.get("calibration_size", 0.2),
            random_state=cfg_train["random_state"],
            stratify=y_train,
        )
    else:
        X_model_raw, y_model = X_train_raw, y_train

    transformer = ChurnFeatureTransformer(
        numerical_cols=cfg_feat["numerical"],
        categorical_cols=cfg_feat["categorical"],
    )
    X_model = transformer.fit_transform(X_model_raw)
    X_test = transformer.transform(X_test_raw)

    # The class weight to train with, pinned in the config or computed from the
    # rows the model fits on. Resolved once so tuning and the final fit use the
    # same value.
    pos_weight = resolve_scale_pos_weight(cfg_model["params"].get("scale_pos_weight"), y_model)

    # Hyperparameter optimization
    if cfg_train.get("optimize", False):
        logger.info("Running Optuna optimization with %d trials", cfg_train["n_trials"])
        study = build_study(cfg_train["random_state"])
        study.optimize(
            lambda trial: objective(
                trial,
                X_model_raw,
                y_model,
                cfg_feat["numerical"],
                cfg_feat["categorical"],
                cfg_train["cv_folds"],
                pos_weight,
            ),
            n_trials=cfg_train["n_trials"],
        )
        best_params = study.best_params
        logger.info("Best params: %s", best_params)
    else:
        best_params = cfg_model["params"]

    # Train final model. best_params may already carry eval_metric /
    # early_stopping_rounds when it comes straight from config (optimize:
    # false), so fill in defaults instead of passing them positionally,
    # which would collide with the unpacked dict.
    final_params = dict(best_params)
    final_params.setdefault("eval_metric", "logloss")
    final_params.setdefault("random_state", 42)
    # Counterweight the churn/no-churn imbalance. The optimize path starts from
    # Optuna's best_params, which never carry scale_pos_weight, so fill in the
    # resolved value (config-pinned or computed off the training split) here too.
    final_params.setdefault("scale_pos_weight", pos_weight)

    with mlflow.start_run():
        if final_params.get("early_stopping_rounds"):
            # Early stopping reads a validation slice held out of the fit. Scaling
            # and encoding that slice with a transform fit on all of X_train (the
            # slice among them) leaks it into the stopping metric, the same way
            # fitting the transform before the split leaked the test set. Fit a
            # throwaway transform on the fit slice alone to choose the round count,
            # then refit on every training row with that count and no early
            # stopping, instead of shipping a model trained on the fit slice only.
            X_fit_raw, X_val_raw, y_fit, y_val = train_test_split(
                X_model_raw,
                y_model,
                test_size=cfg_train.get("validation_size", 0.2),
                random_state=cfg_train["random_state"],
                stratify=y_model,
            )
            es_transformer = ChurnFeatureTransformer(
                numerical_cols=cfg_feat["numerical"],
                categorical_cols=cfg_feat["categorical"],
            )
            X_fit = es_transformer.fit_transform(X_fit_raw)
            X_val = es_transformer.transform(X_val_raw)
            es_model = XGBClassifier(**final_params)
            es_model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

            final_params = dict(final_params)
            final_params.pop("early_stopping_rounds", None)
            final_params["n_estimators"] = es_model.best_iteration + 1

        model = XGBClassifier(**final_params)
        model.fit(X_model, y_model, verbose=False)

        # Wrap the trained model in a calibrator fit on the held-out slice when
        # calibration is on; otherwise serve the model's own probabilities. The
        # calibrator keeps the model's ranking and only reshapes the scores.
        if calibration:
            estimator = calibrate_model(model, transformer.transform(X_cal_raw), y_cal, calibration)
        else:
            estimator = model

        # Evaluate
        y_pred_proba = estimator.predict_proba(X_test)[:, 1]
        y_pred = estimator.predict(X_test)
        auc = roc_auc_score(y_test, y_pred_proba)

        logger.info("Test AUC-ROC: %.4f", auc)
        if calibration:
            logger.info("Test Brier score (%s calibration): %.4f", calibration, brier_score_loss(y_test, y_pred_proba))
        logger.info("\n%s", classification_report(y_test, y_pred))

        # Log to MLflow. We register the transformer and the model together
        # as one pipeline so predict.py always applies the exact same
        # feature transform the model was trained on, instead of the model
        # alone (which would silently score raw, untransformed columns).
        inference_pipeline = Pipeline(
            [
                ("features", transformer),
                ("model", estimator),
            ]
        )

        mlflow.log_params(final_params)
        mlflow.log_metric("auc_roc", auc)
        mlflow.sklearn.log_model(
            inference_pipeline,
            "model",
            registered_model_name=model_name,
            # skops (the newer default) refuses to deserialize our custom
            # ChurnFeatureTransformer / XGBoost classes as "untrusted
            # types". cloudpickle has no such allowlist and round-trips
            # the pipeline as-is.
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )

        logger.info("Model pipeline registered in MLflow as '%s'", model_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/model_config.yaml")
    parser.add_argument("--input", default="data/raw/churn_data.csv")
    parser.add_argument("--model-name", default="xgboost_churn")
    args = parser.parse_args()
    train(args.config, args.input, args.model_name)
