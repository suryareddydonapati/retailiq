"""Common holdout metrics and readable diagnostic plots."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
    }


def outlier_review(sales: pd.DataFrame) -> pd.DataFrame:
    """Summarize unusually high daily targets for human review, without removal."""
    rows = []
    for (store_id, product_id), group in sales.groupby(["store_id", "product_id"], observed=True):
        values = group["units_sold"].astype(float)
        q1, q3 = values.quantile([0.25, 0.75])
        upper_fence = q3 + 1.5 * (q3 - q1)
        rows.append({"store_id": store_id, "product_id": product_id, "rows": int(values.size),
                     "q99_units": float(values.quantile(0.99)), "max_units": float(values.max()),
                     "iqr_review_candidates": int((values > upper_fence).sum()),
                     "review_rule": "above Q3 + 1.5 * IQR; retained in model data"})
    return pd.DataFrame(rows)


def save_diagnostic_plots(actual: np.ndarray, predictions: dict[str, np.ndarray],
                          dates: pd.Series, out_dir: str | Path,
                          selected_model: str | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = list(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, metric in zip(axes, ("mae", "rmse")):
        values = [regression_metrics(actual, predictions[label])[metric] for label in labels]
        ax.bar(labels, values, alpha=0.85, color="#2563eb")
        ax.set_title(metric.upper())
        ax.set_ylabel("Error (units sold)")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(f"Untouched chronological holdout · selected by validation: {selected_model or 'lowest holdout MAE'}")
    fig.tight_layout()
    fig.savefig(out / "model_comparison.png", dpi=150)
    plt.close(fig)

    chosen = selected_model or min(labels, key=lambda label: regression_metrics(actual, predictions[label])["mae"])
    if chosen not in predictions:
        raise ValueError(f"Selected model {chosen!r} has no holdout predictions")
    order = np.argsort(pd.to_datetime(dates).to_numpy())
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pd.to_datetime(dates).iloc[order], actual[order], label="Actual", linewidth=1.2)
    ax.plot(pd.to_datetime(dates).iloc[order], predictions[chosen][order], label=f"{chosen} prediction", linewidth=1.2)
    ax.set_title(f"Chronological holdout: {chosen}")
    ax.set_ylabel("Units sold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "holdout_predictions.png", dpi=150)
    plt.close(fig)

    residuals = actual - predictions[chosen]
    residual_frame = pd.DataFrame({
        "date": pd.to_datetime(dates).to_numpy(),
        "actual": actual,
        "model": chosen,
        "predicted": predictions[chosen],
        "residual": residuals,
    }).sort_values("date")
    residual_frame.to_csv(out / "holdout_residuals.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(predictions[chosen], residuals, alpha=0.35, s=16)
    ax.axhline(0, color="black", linewidth=1)
    ax.set(title=f"Residuals: {chosen}", xlabel="Predicted units", ylabel="Actual − predicted")
    fig.tight_layout()
    fig.savefig(out / "residuals.png", dpi=150)
    plt.close(fig)
