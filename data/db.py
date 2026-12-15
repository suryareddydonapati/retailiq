"""Small SQLite persistence layer for source rows, model runs, and predictions."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from datetime import date, timedelta

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = ROOT / "data" / "retailiq.db"


class MissingSalesHistoryError(ValueError):
    """Raised when exact calendar-day lag records are not stored."""


def connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS sales (
            date TEXT NOT NULL, store_id TEXT NOT NULL, product_id TEXT NOT NULL,
            category TEXT NOT NULL, units_sold REAL NOT NULL,
            PRIMARY KEY(date, store_id, product_id, category)
        );
        CREATE TABLE IF NOT EXISTS model_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            model_name TEXT NOT NULL, data_source TEXT NOT NULL,
            train_rows INTEGER NOT NULL, test_rows INTEGER NOT NULL,
            metrics_json TEXT NOT NULL, artifact_path TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
            date TEXT NOT NULL, store_id TEXT NOT NULL, lag_1 REAL NOT NULL,
            lag_7 REAL NOT NULL, predicted_units REAL NOT NULL, model_name TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS studio_runs (
            run_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, created_at TEXT NOT NULL,
            dataset_name TEXT NOT NULL, dataset_fingerprint TEXT NOT NULL,
            model_name TEXT NOT NULL, candidate_models_json TEXT NOT NULL,
            model_configuration_json TEXT NOT NULL, feature_columns_json TEXT NOT NULL,
            validation_metrics_json TEXT NOT NULL, metrics_json TEXT NOT NULL,
            artifact_path TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS studio_runs_owner_created ON studio_runs(owner_id, created_at DESC);
        CREATE TABLE IF NOT EXISTS studio_run_sales (
            run_id TEXT NOT NULL, date TEXT NOT NULL, store_id TEXT NOT NULL,
            product_id TEXT NOT NULL, category TEXT NOT NULL, units_sold REAL NOT NULL,
            PRIMARY KEY(run_id, date, store_id, product_id, category)
        );
    """)
    return connection


def save_sales(frame: pd.DataFrame, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with connect(db_path) as connection:
        replace_sales(connection, frame)


def replace_sales(connection: sqlite3.Connection, frame: pd.DataFrame) -> None:
    """Replace sales inside a caller-owned SQLite transaction."""
    connection.execute("DELETE FROM sales")
    connection.executemany(
        "INSERT OR REPLACE INTO sales VALUES (?, ?, ?, ?, ?)",
        [(row.date.strftime("%Y-%m-%d"), row.store_id, row.product_id, row.category, float(row.units_sold))
         for row in frame.itertuples(index=False)],
    )


def insert_model_run(connection: sqlite3.Connection, record: dict[str, object]) -> None:
    """Insert a run record inside a caller-owned SQLite transaction."""
    connection.execute(
        "INSERT INTO model_runs(created_at, model_name, data_source, train_rows, test_rows, metrics_json, artifact_path) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (record["created_at"], record["model_name"], record["data_source"], record["train_rows"],
         record["test_rows"], json.dumps(record["metrics"], sort_keys=True), record["artifact_path"]),
    )


def save_model_run(record: dict[str, object], db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with connect(db_path) as connection:
        insert_model_run(connection, record)


def commit_training_state(
    frame: pd.DataFrame, record: dict[str, object], db_path: str | Path,
    staged_artifact: str | Path, active_artifact: str | Path,
) -> None:
    """Commit sales/run rows and publish the staged artifact with rollback on errors.

    SQLite changes share one transaction. Artifact promotion is atomic within its
    filesystem; if the DB commit raises, the prior artifact is restored.
    """
    staged, active = Path(staged_artifact), Path(active_artifact)
    active.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if active.exists():
        descriptor, backup_name = tempfile.mkstemp(prefix=f".{active.name}.", suffix=".backup", dir=active.parent)
        os.close(descriptor)
        backup = Path(backup_name)
        shutil.copy2(active, backup)
    connection = connect(db_path)
    published = False
    try:
        connection.execute("BEGIN IMMEDIATE")
        replace_sales(connection, frame)
        insert_model_run(connection, record)
        os.replace(staged, active)
        published = True
        connection.commit()
    except Exception:
        connection.rollback()
        if published:
            if backup and backup.exists():
                os.replace(backup, active)
                backup = None
            elif active.exists():
                active.unlink()
        raise
    finally:
        connection.close()
        if backup and backup.exists():
            backup.unlink()
        if staged.exists():
            staged.unlink()


def save_prediction(record: dict[str, object], db_path: str | Path = DEFAULT_DB_PATH) -> None:
    with connect(db_path) as connection:
        connection.execute(
            "INSERT INTO predictions(created_at,date,store_id,lag_1,lag_7,predicted_units,model_name) VALUES (?,?,?,?,?,?,?)",
            (record["created_at"], record["date"], record["store_id"], record["lag_1"], record["lag_7"],
             record["predicted_units"], record["model_name"]),
        )


def read_calendar_lags(
    store_id: str, forecast_date: date, db_path: str | Path = DEFAULT_DB_PATH,
    product_id: str | None = None, required_lags: tuple[str, ...] | list[str] | None = None,
) -> tuple[float, float]:
    """Return exact store or store-product calendar lags without filling gaps."""
    lag_dates = [forecast_date - timedelta(days=1), forecast_date - timedelta(days=7)]
    date_labels = [item.isoformat() for item in lag_dates]
    with connect(db_path) as connection:
        if product_id is None:
            rows = connection.execute(
                "SELECT date, SUM(units_sold) AS units FROM sales "
                "WHERE store_id = ? AND date IN (?, ?) GROUP BY date",
                (store_id, *date_labels),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT date, SUM(units_sold) AS units FROM sales "
                "WHERE store_id = ? AND product_id = ? AND date IN (?, ?) GROUP BY date",
                (store_id, product_id, *date_labels),
            ).fetchall()
    values = {row["date"]: float(row["units"]) for row in rows}
    required = set(required_lags if required_lags is not None else ("lag_1", "lag_7"))
    if required - {"lag_1", "lag_7"}:
        raise ValueError("Only lag_1 and lag_7 can be read from saved history.")
    missing = [label for lag, label in zip(("lag_1", "lag_7"), date_labels) if lag in required and label not in values]
    if missing:
        raise MissingSalesHistoryError(
            "No stored sales history for required calendar date(s): " + ", ".join(missing)
        )
    return values.get(date_labels[0], float("nan")), values.get(date_labels[1], float("nan"))


def _studio_run_dict(row: sqlite3.Row | None) -> dict[str, object] | None:
    if row is None:
        return None
    result = dict(row)
    for field in ("candidate_models", "model_configuration", "feature_columns", "validation_metrics", "metrics"):
        database_field = f"{field}_json"
        result[field] = json.loads(result.pop(database_field))
    result["is_active"] = bool(result["is_active"])
    return result


def save_studio_run(
    owner_id: str, record: dict[str, object], sales_frame: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Register a completed run and its matching normalized history in one transaction."""
    with connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "INSERT INTO studio_runs(run_id,owner_id,created_at,dataset_name,dataset_fingerprint,model_name,"
            "candidate_models_json,model_configuration_json,feature_columns_json,validation_metrics_json,metrics_json,artifact_path) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (record["run_id"], owner_id, record["created_at"], record["dataset_name"],
             record["dataset_fingerprint"], record["model_name"],
             json.dumps(record["candidate_models"], sort_keys=True),
             json.dumps(record["model_configuration"], sort_keys=True),
             json.dumps(record["feature_columns"], sort_keys=True),
             json.dumps(record["validation_metrics"], sort_keys=True),
             json.dumps(record["metrics"], sort_keys=True), record["artifact_path"]),
        )
        connection.executemany(
            "INSERT INTO studio_run_sales VALUES (?,?,?,?,?,?)",
            [(record["run_id"], row.date.strftime("%Y-%m-%d"), row.store_id, row.product_id,
              row.category, float(row.units_sold)) for row in sales_frame.itertuples(index=False)],
        )


def get_studio_run(owner_id: str, run_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, object] | None:
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM studio_runs WHERE owner_id = ? AND run_id = ?", (owner_id, run_id),
        ).fetchone()
    return _studio_run_dict(row)


def get_studio_run_sales(
    owner_id: str, run_id: str, db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame | None:
    """Read the normalized dataset snapshot only when the run belongs to owner_id."""
    with connect(db_path) as connection:
        authorized = connection.execute(
            "SELECT 1 FROM studio_runs WHERE owner_id = ? AND run_id = ?", (owner_id, run_id),
        ).fetchone()
        if authorized is None:
            return None
        return pd.read_sql_query(
            "SELECT date,store_id,product_id,category,units_sold FROM studio_run_sales "
            "WHERE run_id = ? ORDER BY store_id,product_id,date,category", connection, params=(run_id,),
        ).assign(date=lambda data: pd.to_datetime(data["date"]))


def list_studio_runs(owner_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, object]]:
    with connect(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM studio_runs WHERE owner_id = ? ORDER BY created_at DESC", (owner_id,),
        ).fetchall()
    return [_studio_run_dict(row) for row in rows if row is not None]


def activate_studio_run(owner_id: str, run_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Activate a model only inside the caller's private Studio registry."""
    with connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        exists = connection.execute(
            "SELECT 1 FROM studio_runs WHERE owner_id = ? AND run_id = ?", (owner_id, run_id),
        ).fetchone()
        if exists is None:
            raise KeyError("Model run not found")
        connection.execute("UPDATE studio_runs SET is_active = 0 WHERE owner_id = ?", (owner_id,))
        connection.execute("UPDATE studio_runs SET is_active = 1 WHERE owner_id = ? AND run_id = ?", (owner_id, run_id))


def get_active_studio_run(owner_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, object] | None:
    with connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM studio_runs WHERE owner_id = ? AND is_active = 1 ORDER BY created_at DESC LIMIT 1",
            (owner_id,),
        ).fetchone()
    return _studio_run_dict(row)


def read_studio_calendar_lags(
    owner_id: str, run_id: str, store_id: str, product_id: str,
    forecast_date: date, db_path: str | Path = DEFAULT_DB_PATH,
    required_lags: tuple[str, ...] | list[str] | None = None,
) -> tuple[float, float]:
    """Read exact store-product lag dates from that owner's active run snapshot."""
    lag_dates = [forecast_date - timedelta(days=1), forecast_date - timedelta(days=7)]
    date_labels = [item.isoformat() for item in lag_dates]
    with connect(db_path) as connection:
        authorized = connection.execute(
            "SELECT 1 FROM studio_runs WHERE owner_id = ? AND run_id = ? AND is_active = 1",
            (owner_id, run_id),
        ).fetchone()
        if authorized is None:
            raise KeyError("Active model run not found")
        rows = connection.execute(
            "SELECT date, SUM(units_sold) AS units FROM studio_run_sales WHERE run_id = ? AND store_id = ? "
            "AND product_id = ? AND date IN (?, ?) GROUP BY date",
            (run_id, store_id, product_id, *date_labels),
        ).fetchall()
    values = {row["date"]: float(row["units"]) for row in rows}
    required = set(required_lags if required_lags is not None else ("lag_1", "lag_7"))
    if required - {"lag_1", "lag_7"}:
        raise ValueError("Only lag_1 and lag_7 can be read from saved history.")
    missing = [label for lag, label in zip(("lag_1", "lag_7"), date_labels) if lag in required and label not in values]
    if missing:
        raise MissingSalesHistoryError("Required prior sales history is unavailable for this date")
    return values.get(date_labels[0], float("nan")), values.get(date_labels[1], float("nan"))
