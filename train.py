"""Chronological model comparison and local artifact creation."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data.db import DEFAULT_DB_PATH, commit_training_state
from data.load import DEFAULT_DATA_PATH, load_sales, make_synthetic_sales
from evaluate import outlier_review, regression_metrics, save_diagnostic_plots
from features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, build_features
from data.clean import SALES_COLUMNS, clean_sales

ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACT = ROOT / "artifacts" / "retailiq_model.joblib"
OUTPUTS_DIR = ROOT / "outputs"


def make_preprocessor(feature_columns: Sequence[str] = FEATURE_COLUMNS) -> ColumnTransformer:
    """Create fresh transformers; they are fitted only by the training pipeline."""
    numeric_features = [column for column in feature_columns if column in NUMERIC_FEATURES]
    categorical_features = [column for column in feature_columns if column in CATEGORICAL_FEATURES]
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical, categorical_features))
    return ColumnTransformer(transformers)


MODEL_NAMES = ("Naive lag_1", "KNeighborsRegressor", "RandomForestRegressor", "MLPRegressor")
DEFAULT_MODEL_CONFIGURATION: dict[str, dict[str, object]] = {
    "KNeighborsRegressor": {"n_neighbors": 8, "weights": "distance", "p": 2},
    "RandomForestRegressor": {"n_estimators": 180, "max_depth": None, "min_samples_leaf": 2},
    "MLPRegressor": {"hidden_layer_sizes": (8, 4), "alpha": 0.1, "max_iter": 600},
}


def _bounded_int(config: Mapping[str, object], key: str, default: int, minimum: int, maximum: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not minimum <= int(value) <= maximum:
        raise ValueError(f"{key} must be an integer between {minimum} and {maximum}.")
    return int(value)


def build_model_candidates(
    candidate_names: Sequence[str] | None = None,
    model_configuration: Mapping[str, Mapping[str, object]] | None = None,
    *, training_rows: int | None = None,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """Build selected built-in candidates after applying explicit safe limits."""
    names = list(MODEL_NAMES if candidate_names is None else candidate_names)
    if not names or len(names) != len(set(names)) or set(names) - set(MODEL_NAMES):
        raise ValueError("Choose one or more supported forecasting candidates.")
    supplied = model_configuration or {}
    defaults = {name: dict(values) for name, values in DEFAULT_MODEL_CONFIGURATION.items()}
    allowed_settings = {
        "KNeighborsRegressor": {"n_neighbors", "weights", "p"},
        "RandomForestRegressor": {"n_estimators", "max_depth", "min_samples_leaf"},
        "MLPRegressor": {"hidden_layer_sizes", "alpha", "max_iter"},
    }
    for model_name, values in supplied.items():
        if model_name not in defaults or not isinstance(values, Mapping):
            raise ValueError("Model settings contain an unsupported candidate.")
        if set(values) - allowed_settings[model_name]:
            raise ValueError(f"Unsupported {model_name} setting. Choose from the available Studio controls.")
        defaults[model_name].update(values)

    candidates: dict[str, object] = {}
    if "KNeighborsRegressor" in names:
        config = defaults["KNeighborsRegressor"]
        neighbors = _bounded_int(config, "n_neighbors", 8, 1, 50)
        if training_rows is not None and neighbors > training_rows:
            raise ValueError(f"KNN neighbors cannot exceed the {training_rows} available training rows.")
        weights = config.get("weights", "distance")
        p = _bounded_int(config, "p", 2, 1, 2)
        if weights not in ("uniform", "distance"):
            raise ValueError("KNN weights must be 'uniform' or 'distance'.")
        candidates["KNeighborsRegressor"] = KNeighborsRegressor(
            n_neighbors=neighbors, weights=weights, p=p, n_jobs=-1,
        )
        defaults["KNeighborsRegressor"] = {"n_neighbors": neighbors, "weights": weights, "p": p}
    if "RandomForestRegressor" in names:
        config = defaults["RandomForestRegressor"]
        trees = _bounded_int(config, "n_estimators", 180, 20, 300)
        leaf = _bounded_int(config, "min_samples_leaf", 2, 1, 20)
        depth = config.get("max_depth")
        if depth is not None:
            depth = _bounded_int(config, "max_depth", 20, 2, 30)
        candidates["RandomForestRegressor"] = RandomForestRegressor(
            n_estimators=trees, max_depth=depth, min_samples_leaf=leaf,
            max_features=0.9, random_state=42, n_jobs=-1,
        )
        defaults["RandomForestRegressor"] = {"n_estimators": trees, "max_depth": depth, "min_samples_leaf": leaf}
    if "MLPRegressor" in names:
        config = defaults["MLPRegressor"]
        hidden = config.get("hidden_layer_sizes", (8, 4))
        if isinstance(hidden, int):
            hidden = (hidden,)
        if not isinstance(hidden, (tuple, list)) or not 1 <= len(hidden) <= 3:
            raise ValueError("MLP hidden layers must contain one to three layer widths.")
        hidden_layers = tuple(_bounded_int({"width": value}, "width", 8, 2, 64) for value in hidden)
        max_iter = _bounded_int(config, "max_iter", 600, 100, 1000)
        alpha_value = config.get("alpha", 0.1)
        if isinstance(alpha_value, bool) or not isinstance(alpha_value, (int, float)) or not 0.0001 <= float(alpha_value) <= 1.0:
            raise ValueError("MLP alpha must be between 0.0001 and 1.0.")
        alpha = float(alpha_value)
        candidates["MLPRegressor"] = TransformedTargetRegressor(
            regressor=MLPRegressor(hidden_layer_sizes=hidden_layers, activation="relu", solver="lbfgs",
                alpha=alpha, max_iter=max_iter, tol=0.001, early_stopping=False, random_state=42),
            transformer=StandardScaler(),
        )
        defaults["MLPRegressor"] = {"hidden_layer_sizes": hidden_layers, "alpha": alpha, "max_iter": max_iter}
    if "Naive lag_1" in names:
        candidates["Naive lag_1"] = NaiveLag1Predictor()
    # Keep output ordering identical to the user's candidate ordering.
    candidates = {name: candidates[name] for name in names}
    return candidates, {name: defaults[name] for name in defaults if name in names}


def split_chronologically(frame: pd.DataFrame, test_fraction: float = 0.2):
    """Split at a timestamp boundary; no shuffled or random validation rows."""
    dates = np.sort(frame["date"].unique())
    if len(dates) < 20:
        raise ValueError("At least 20 distinct feature dates are needed for chronological evaluation")
    cutoff_index = max(1, int(len(dates) * (1 - test_fraction)))
    cutoff = pd.Timestamp(dates[cutoff_index])
    train = frame[frame["date"] < cutoff].copy()
    test = frame[frame["date"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition")
    return train, test, cutoff


class NaiveLag1Predictor:
    """Serializable predictor with the same input interface as a fitted pipeline."""

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["lag_1"].to_numpy(dtype=float)


def split_train_validation_holdout(
    frame: pd.DataFrame, *, holdout_fraction: float = 0.2, validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Split by date into model-fit, selection-validation, and final holdout periods."""
    dates = np.sort(frame["date"].unique())
    if len(dates) < 5:
        raise ValueError("At least 5 distinct feature dates are needed for train/validation/holdout")
    holdout_index = max(1, int(len(dates) * (1 - holdout_fraction)))
    if holdout_index >= len(dates):
        raise ValueError("Chronological split produced an empty final holdout")
    development_dates = dates[:holdout_index]
    validation_index = max(1, int(len(development_dates) * (1 - validation_fraction)))
    if validation_index >= len(development_dates):
        raise ValueError("Chronological split produced an empty validation period")
    train_end = pd.Timestamp(development_dates[validation_index])
    holdout_start = pd.Timestamp(dates[holdout_index])
    train = frame[frame["date"] < train_end].copy()
    validation = frame[(frame["date"] >= train_end) & (frame["date"] < holdout_start)].copy()
    holdout = frame[frame["date"] >= holdout_start].copy()
    if train.empty or validation.empty or holdout.empty:
        raise ValueError("Chronological split produced an empty partition")
    return train, validation, holdout, train_end, holdout_start


def train_and_evaluate(
    sales: pd.DataFrame, data_source: str = "unknown", artifact_path: str | Path = DEFAULT_ARTIFACT,
    db_path: str | Path = DEFAULT_DB_PATH, out_dir: str | Path = OUTPUTS_DIR, *,
    candidate_models: Sequence[str] | None = None,
    model_configuration: Mapping[str, Mapping[str, object]] | None = None,
    feature_columns: Sequence[str] | None = None,
    dataset_metadata: Mapping[str, object] | None = None,
    run_id: str | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    sales = clean_sales(sales)
    selected_features = list(feature_columns if feature_columns is not None else FEATURE_COLUMNS)
    if not selected_features or len(selected_features) != len(set(selected_features)):
        raise ValueError("Choose one or more unique forecasting features.")
    unsupported_features = set(selected_features) - set(FEATURE_COLUMNS)
    if unsupported_features:
        raise ValueError(f"Unsupported forecasting feature(s): {sorted(unsupported_features)}")
    selected_candidates = list(MODEL_NAMES if candidate_models is None else candidate_models)
    if "Naive lag_1" in selected_candidates and "lag_1" not in selected_features:
        raise ValueError("The naive lag 1 baseline requires the lag_1 feature.")
    required_lags = [name for name in ("lag_1", "lag_7") if name in selected_features]
    featured = build_features(sales, required_lags=required_lags)
    train, validation, holdout, validation_cutoff, holdout_cutoff = split_train_validation_holdout(featured)
    candidate_estimators, effective_configuration = build_model_candidates(
        selected_candidates, model_configuration, training_rows=len(train),
    )
    progress_total = len(candidate_estimators) * 2 + 1
    progress_completed = 0

    def report_progress(message: str) -> None:
        if progress_callback:
            progress_callback(message, progress_completed, progress_total)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    review = outlier_review(sales)
    review.insert(0, "data_source", data_source)
    review.to_csv(out_path / "outlier_review.csv", index=False)
    validation_x = validation[selected_features]
    validation_y = validation["units_sold"].to_numpy(dtype=float)
    selection_predictions: dict[str, np.ndarray] = {}
    training_duration: dict[str, dict[str, float]] = {}
    if "Naive lag_1" in candidate_estimators:
        training_duration["Naive lag_1"] = {
            "validation_fit_seconds": 0.0, "holdout_refit_seconds": 0.0, "total_fit_seconds": 0.0,
        }
    if "Naive lag_1" in candidate_estimators:
        report_progress("Evaluating the naive baseline on validation dates…")
        selection_predictions["Naive lag_1"] = validation["lag_1"].to_numpy(dtype=float)
        progress_completed += 1
        report_progress("Naive baseline validation complete")
    for name, estimator in candidate_estimators.items():
        if name == "Naive lag_1":
            continue
        report_progress(f"Training {name} on the earlier training period…")
        pipeline = Pipeline([("preprocessor", make_preprocessor(selected_features)), ("model", clone(estimator))])
        fit_started = time.perf_counter()
        pipeline.fit(train[selected_features], train["units_sold"].to_numpy(dtype=float))
        validation_fit_seconds = time.perf_counter() - fit_started
        training_duration[name] = {
            "validation_fit_seconds": validation_fit_seconds,
            "holdout_refit_seconds": 0.0,
            "total_fit_seconds": validation_fit_seconds,
        }
        selection_predictions[name] = np.maximum(0, pipeline.predict(validation_x))
        progress_completed += 1
        report_progress(f"Validation evaluation complete for {name}")
    selection_metrics = {
        name: regression_metrics(validation_y, prediction)
        for name, prediction in selection_predictions.items()
    }
    best_name = min(selection_metrics, key=lambda name: selection_metrics[name]["mae"])

    # Refit every learned candidate on all pre-holdout observations. The final
    # holdout has not influenced the selected model or any training step.
    development = pd.concat([train, validation], ignore_index=True)
    holdout_x = holdout[selected_features]
    holdout_y = holdout["units_sold"].to_numpy(dtype=float)
    final_predictions: dict[str, np.ndarray] = {}
    if "Naive lag_1" in candidate_estimators:
        report_progress("Evaluating the naive baseline on untouched holdout dates…")
        final_predictions["Naive lag_1"] = holdout["lag_1"].to_numpy(dtype=float)
        progress_completed += 1
        report_progress("Naive baseline holdout evaluation complete")
    final_fitted: dict[str, Pipeline] = {}
    for name, estimator in candidate_estimators.items():
        if name == "Naive lag_1":
            continue
        report_progress(f"Refitting {name} on pre-holdout dates…")
        pipeline = Pipeline([("preprocessor", make_preprocessor(selected_features)), ("model", clone(estimator))])
        fit_started = time.perf_counter()
        pipeline.fit(development[selected_features], development["units_sold"].to_numpy(dtype=float))
        refit_seconds = time.perf_counter() - fit_started
        training_duration[name]["holdout_refit_seconds"] = refit_seconds
        training_duration[name]["total_fit_seconds"] += refit_seconds
        final_fitted[name] = pipeline
        final_predictions[name] = np.maximum(0, pipeline.predict(holdout_x))
        progress_completed += 1
        report_progress(f"Holdout evaluation complete for {name}")
    metrics = {
        name: regression_metrics(holdout_y, prediction)
        for name, prediction in final_predictions.items()
    }
    baseline_mae = metrics.get("Naive lag_1", {}).get("mae")
    baseline_improvement_pct = {
        name: (0.0 if name == "Naive lag_1" else
               (float((baseline_mae - values["mae"]) / baseline_mae * 100)
                if baseline_mae is not None and baseline_mae > 0 else None))
        for name, values in metrics.items()
    }
    residual_summary = {
        name: {
            "mean": float(np.mean(holdout_y - prediction)),
            "standard_deviation": float(np.std(holdout_y - prediction, ddof=0)),
            "maximum_absolute": float(np.max(np.abs(holdout_y - prediction))),
        }
        for name, prediction in final_predictions.items()
    }
    training_diagnostics: dict[str, dict[str, object]] = {}
    for name, fitted_pipeline in final_fitted.items():
        fitted_model = fitted_pipeline.named_steps["model"]
        estimator = getattr(fitted_model, "regressor_", fitted_model)
        diagnostics: dict[str, object] = {}
        if hasattr(estimator, "n_iter_"):
            iterations = int(estimator.n_iter_)
            configured = effective_configuration.get(name, {}).get("max_iter")
            diagnostics.update({
                "iterations": iterations,
                "max_iterations": int(configured) if configured is not None else None,
                "reached_iteration_limit": bool(configured is not None and iterations >= int(configured)),
            })
        training_diagnostics[name] = diagnostics
    winning_predictor = final_fitted[best_name] if best_name in final_fitted else NaiveLag1Predictor()
    trained_at = datetime.now(timezone.utc).isoformat()
    run_id = run_id or trained_at.replace(":", "-").replace("+00:00", "Z")
    run_plot_dir = out_path / run_id
    save_diagnostic_plots(holdout_y, final_predictions, holdout["date"], run_plot_dir, selected_model=best_name)

    artifact = Path(artifact_path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    descriptor, staged_name = tempfile.mkstemp(prefix=f".{artifact.stem}.", suffix=".staged", dir=artifact.parent)
    os.close(descriptor)
    staged_artifact = Path(staged_name)
    record: dict[str, object] = {
        "model_name": best_name, "pipeline": winning_predictor, "feature_columns": selected_features,
        "data_source": data_source, "metrics": metrics, "selection_metrics": selection_metrics,
        "known_store_ids": sorted(str(value) for value in development["store_id"].dropna().unique()),
        "known_product_ids": sorted(str(value) for value in development["product_id"].dropna().unique()),
        "product_categories": {str(product): sorted(str(value) for value in group["category"].dropna().unique())
                               for product, group in development.groupby("product_id", observed=True)},
        "feature_defaults": {
            "product_id": (str(development["product_id"].dropna().iloc[0])
                           if development["product_id"].nunique(dropna=True) == 1 else None),
            "category": (str(development["category"].dropna().iloc[0])
                         if development["category"].nunique(dropna=True) == 1 else None),
        },
        "candidate_models": selected_candidates, "model_configuration": effective_configuration,
        "training_duration": training_duration,
        "baseline_improvement_pct": baseline_improvement_pct,
        "residual_summary": residual_summary,
        "training_diagnostics": training_diagnostics,
        "dataset_metadata": dict(dataset_metadata or {}),
        "trained_at": trained_at, "run_id": run_id,
        "validation_cutoff": validation_cutoff.strftime("%Y-%m-%d"),
        "training_cutoff": holdout_cutoff.strftime("%Y-%m-%d"), "train_rows": int(len(development)),
        "validation_rows": int(len(validation)), "test_rows": int(len(holdout)),
        "last_observed_date": sales["date"].max().strftime("%Y-%m-%d"),
        "plot_paths": {name: str((run_plot_dir / filename).resolve()) for name, filename in {
            "model_comparison": "model_comparison.png",
            "holdout_predictions": "holdout_predictions.png",
            "residuals": "residuals.png",
            "residual_data": "holdout_residuals.csv",
        }.items()},
    }
    try:
        joblib.dump(record, staged_artifact)
    except Exception:
        staged_artifact.unlink(missing_ok=True)
        raise
    run = {key: record[key] for key in ("model_name", "data_source", "train_rows", "test_rows", "metrics")}
    run.update(created_at=record["trained_at"], artifact_path=str(artifact.resolve()))
    try:
        commit_training_state(sales, run, db_path, staged_artifact, artifact)
    except Exception:
        staged_artifact.unlink(missing_ok=True)
        raise
    progress_completed += 1
    report_progress("Saved the model and evaluation outputs")
    summary = {key: record[key] for key in (
        "model_name", "data_source", "validation_cutoff", "training_cutoff", "train_rows",
        "validation_rows", "test_rows", "metrics", "selection_metrics", "run_id",
        "candidate_models", "model_configuration", "dataset_metadata", "feature_columns",
        "training_duration", "baseline_improvement_pct", "residual_summary", "training_diagnostics",
    )}
    summary["artifact_path"] = str(artifact.resolve())
    summary["plots"] = [str((run_plot_dir / name).resolve()) for name in
                        ("model_comparison.png", "holdout_predictions.png", "residuals.png")]
    summary["residual_data_path"] = str((run_plot_dir / "holdout_residuals.csv").resolve())
    return summary


def source_label_for_file(path: str | Path) -> str:
    """Describe an input by its detected schema without asserting its publisher."""
    candidate = Path(path)
    columns = set(pd.read_excel(candidate, nrows=0).columns if candidate.suffix.lower() in {".xlsx", ".xls"}
                  else pd.read_csv(candidate, nrows=0).columns)
    transaction_columns = {"InvoiceNo", "InvoiceDate", "Quantity", "Country"}
    if transaction_columns.issubset(columns):
        schema = "transaction_schema"
    elif set(SALES_COLUMNS).issubset(columns):
        schema = "normalized_sales_schema"
    else:
        schema = "user_file_schema"
    return f"{schema}:{candidate.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["uci", "synthetic"], default="uci")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()
    sales = make_synthetic_sales() if args.source == "synthetic" else load_sales(args.data)
    source = "synthetic_demo" if args.source == "synthetic" else source_label_for_file(args.data)
    result = train_and_evaluate(sales, source, args.artifact, args.db)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
