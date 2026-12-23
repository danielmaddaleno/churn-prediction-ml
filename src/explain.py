"""SHAP-based model explanations."""

import argparse
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from data_loader import load_data
from predict import load_registered_model, select_feature_frame

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = "configs/model_config.yaml"
DEFAULT_MODEL_URI = "models:/xgboost_churn/latest"


def _tree_estimator(estimator):
    """Return the tree estimator shap.TreeExplainer can read.

    With calibration on, train.py's final step is a CalibratedClassifierCV
    wrapping the frozen tree, which TreeExplainer rejects. Calibration is a
    monotonic reshape of the score, so the attributions belong to the tree
    underneath; reach through to it. A plain estimator is returned unchanged.
    """
    if isinstance(estimator, CalibratedClassifierCV):
        inner = estimator.calibrated_classifiers_[0].estimator
        return getattr(inner, "estimator", inner)  # unwrap FrozenEstimator
    return estimator


def _tree_step_and_features(model, X: pd.DataFrame) -> tuple:
    """Reduce a fitted Pipeline to its tree step and the frame that step sees.

    train.py registers the feature transformer and the classifier together, so
    anything loaded from the MLflow registry arrives here as a Pipeline, and
    shap.TreeExplainer only accepts the tree estimator itself. A bare
    estimator is passed through with its features untouched.
    """
    if not isinstance(model, Pipeline):
        return _tree_estimator(model), X

    estimator = _tree_estimator(model.steps[-1][1])

    # Call the fitted transformers directly rather than slicing the pipeline:
    # ChurnFeatureTransformer keeps its state in self.scaler / self.label_encoders,
    # and check_is_fitted only recognises attributes named with a trailing
    # underscore, so a sliced pipeline reports itself as unfitted.
    X_features = X
    for _, step in model.steps[:-1]:
        X_features = step.transform(X_features)

    if not isinstance(X_features, pd.DataFrame):
        X_features = pd.DataFrame(X_features, columns=getattr(estimator, "feature_names_in_", None), index=X.index)
    return estimator, X_features


def explain_global(model, X: pd.DataFrame, output_path: str = "shap_summary.png"):
    """Generate global SHAP feature importance plot.

    Args:
        model: A fitted tree model, or the Pipeline train.py registers.
        X: The frame the model scores. Raw columns when model is a Pipeline.
    """
    estimator, X_features = _tree_step_and_features(model, X)
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_features)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_features, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Global SHAP summary saved to %s", output_path)


def explain_local(model, X: pd.DataFrame, idx: int) -> dict:
    """Explain a single prediction with SHAP.

    Args:
        model: A fitted tree model, or the Pipeline train.py registers.
        X: The frame the model scores. Raw columns when model is a Pipeline.
        idx: Positional row index to explain (negative indexing allowed,
            same as ``DataFrame.iloc``).

    Raises:
        IndexError: If ``idx`` is outside the rows of ``X``.
    """
    # Validate the row index up front so an out-of-range value fails with a
    # clear message here instead of a bare "positional indexers are
    # out-of-bounds" from iloc after building the (expensive) explainer.
    n_rows = len(X)
    if not -n_rows <= idx < n_rows:
        raise IndexError(f"row index {idx} is out of range for {n_rows} rows")

    estimator, X_features = _tree_step_and_features(model, X.iloc[[idx]])
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_features)

    feature_impacts = dict(zip(X_features.columns, shap_values[0]))
    sorted_impacts = dict(sorted(feature_impacts.items(), key=lambda x: abs(x[1]), reverse=True))

    top_drivers = list(sorted_impacts.items())[:5]
    logger.info("Top churn drivers for row %d: %s", idx, top_drivers)

    return {
        "index": idx,
        "base_value": float(explainer.expected_value),
        "feature_impacts": sorted_impacts,
        "top_drivers": {k: round(v, 4) for k, v in top_drivers},
    }


def explain_cohort(model, X: pd.DataFrame, cohort_mask: np.ndarray) -> pd.DataFrame:
    """Aggregate SHAP explanations for a cohort of customers.

    Returns a feature table ranked by ``mean_abs_shap`` (how much the feature
    moves this cohort's churn score) with a signed ``mean_shap`` beside it. The
    sign is the direction: positive means the feature pushes the cohort toward
    churn, negative means it holds the cohort back. Magnitude alone ranks the
    drivers; the sign is what says whether a segment churns because of a feature
    or in spite of it, which is the call a cohort analysis turns on.

    Raises:
        ValueError: If ``cohort_mask`` selects no rows.
    """
    # A cohort filter that matches nobody (e.g. "tenure > 100" on a dataset
    # capped at 72) otherwise slips through as an empty frame. SHAP then
    # returns a zero-row result whose column mean is all NaN, so the caller
    # gets a plausible-looking importance table full of NaN instead of an
    # error. Fail loudly up front, before building the explainer.
    X_cohort = X[cohort_mask]
    if len(X_cohort) == 0:
        raise ValueError("cohort_mask selected 0 rows; nothing to explain")

    estimator, X_features = _tree_step_and_features(model, X_cohort)
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_features)

    shap_frame = pd.DataFrame(shap_values, columns=X_features.columns)
    summary = pd.DataFrame(
        {
            "mean_abs_shap": shap_frame.abs().mean(),
            "mean_shap": shap_frame.mean(),
        }
    )
    return summary.sort_values("mean_abs_shap", ascending=False)


def cohort_mask_from_query(df: pd.DataFrame, query: str) -> np.ndarray:
    """Turn a --cohort filter string into a boolean row mask over ``df``.

    The filter is a pandas query expression over the input columns, so it can
    pick a segment by any of them (`tenure < 12`, `contract_type ==
    'Month-to-month'`), not only the model's features.

    Raises:
        ValueError: If the expression does not parse or is not a boolean condition.
    """
    try:
        mask = df.eval(query)
    except Exception as exc:
        raise ValueError(
            f"could not evaluate --cohort filter {query!r}: {exc}. "
            f'Write it as a pandas query over the input columns {list(df.columns)}, e.g. "tenure < 12".'
        ) from exc
    if not pd.api.types.is_bool_dtype(mask):
        raise ValueError(
            f'--cohort filter {query!r} has to be a boolean condition (e.g. "tenure < 12"), '
            f"but it evaluated to {getattr(mask, 'dtype', type(mask).__name__)}"
        )
    return np.asarray(mask, dtype=bool)


def main(argv: list[str] | None = None) -> dict | pd.DataFrame | None:
    """Run SHAP explanations for a registered model from the command line.

    Loads the pipeline train.py registers, reads the same raw feature columns
    predict.py uses, and writes a global importance plot. With --cohort it also
    returns a segment's aggregated drivers, and with --row one customer's local
    explanation (which takes precedence as the return value when both are given).
    """
    parser = argparse.ArgumentParser(description="SHAP explanations for a registered churn model")
    parser.add_argument("--input", required=True, help="CSV of customers to explain")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--model-uri", default=DEFAULT_MODEL_URI)
    parser.add_argument("--output", default="shap_summary.png", help="path for the global summary plot")
    parser.add_argument("--row", type=int, default=None, help="iloc position of a customer to explain locally")
    parser.add_argument(
        "--cohort",
        default=None,
        help='pandas query selecting a segment to explain together, e.g. "tenure < 12"',
    )
    args = parser.parse_args(argv)

    df = load_data(args.input, require_target=False)
    X = select_feature_frame(df, args.config)
    model = load_registered_model(args.model_uri)

    explain_global(model, X, args.output)

    result: dict | pd.DataFrame | None = None

    if args.cohort is not None:
        mask = cohort_mask_from_query(df, args.cohort)
        cohort_importance = explain_cohort(model, X, mask)
        logger.info(
            "Cohort %r (%d customers) churn drivers:\n%s",
            args.cohort,
            int(mask.sum()),
            cohort_importance.to_string(),
        )
        result = cohort_importance

    if args.row is not None:
        explanation = explain_local(model, X, args.row)
        logger.info("Top churn drivers for row %d: %s", args.row, explanation["top_drivers"])
        result = explanation

    return result


if __name__ == "__main__":
    # The cohort and local driver tables, and the "summary saved to" line, are
    # emitted through logger.info. With no handler on the root logger they sit
    # below the default WARNING threshold and never print, so `make explain`
    # and `make explain-cohort` ran silently. Configure logging on the script
    # path only, leaving main()'s callers (the CLI tests) unaffected.
    logging.basicConfig(level=logging.INFO)

    main()
