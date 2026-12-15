import joblib
from streamlit.testing.v1 import AppTest

from data.load import make_synthetic_sales
from train import train_and_evaluate
from ui_feedback import session_cached_load, upload_dataset_key


class PlaceholderPredictor:
    def predict(self, frame):
        return [1.0]


def test_upload_parse_cache_reuses_only_same_session_file_and_worksheet():
    first_session = {}
    second_session = {}
    calls = []
    loader = lambda: calls.append("parsed") or object()
    sheet_one = upload_dataset_key("same-file", "Year 1")
    sheet_two = upload_dataset_key("same-file", "Year 2")

    first_value, cache_miss = session_cached_load(first_session, "upload", sheet_one, loader)
    reused_value, cache_hit = session_cached_load(first_session, "upload", sheet_one, loader)
    _, other_sheet_miss = session_cached_load(first_session, "upload", sheet_two, loader)
    _, other_session_miss = session_cached_load(second_session, "upload", sheet_one, loader)

    assert first_value is reused_value
    assert cache_miss and not cache_hit and other_sheet_miss and other_session_miss
    assert calls == ["parsed", "parsed", "parsed"]


def test_training_reports_only_completed_evaluation_milestones(tmp_path):
    progress = []
    train_and_evaluate(
        make_synthetic_sales(days=80), "synthetic_progress_test",
        tmp_path / "model.joblib", tmp_path / "retail.sqlite", tmp_path / "plots",
        candidate_models=["Naive lag_1"], feature_columns=["lag_1"],
        progress_callback=lambda message, completed, total: progress.append((message, completed, total)),
    )

    assert progress
    totals = {item[2] for item in progress}
    assert totals == {3}  # validation, holdout, and saved result
    completed = [item[1] for item in progress]
    assert completed == sorted(completed)
    assert completed[-1] == 3
    assert progress[-1][0] == "Saved the model and evaluation outputs"


def test_analytics_cache_is_session_scoped_and_reused_on_rerun():
    first = AppTest.from_file("dashboard.py", default_timeout=30).run()
    assert not first.exception
    first_cache = first.session_state["retailiq_analytics_cache"]
    assert first_cache
    first_cache["session_probe"] = True

    overview = first.radio[0].set_value("Sales Analytics").run()
    assert not overview.exception
    assert overview.session_state["retailiq_analytics_cache"]["session_probe"] is True
    assert any("Reused this session's calculations" in item.value for item in overview.caption)

    second = AppTest.from_file("dashboard.py", default_timeout=30).run()
    assert not second.exception
    assert "session_probe" not in second.session_state["retailiq_analytics_cache"]


def test_forecast_submit_is_disabled_while_session_request_is_running(tmp_path, monkeypatch):
    artifact = tmp_path / "model.joblib"
    joblib.dump({
        "pipeline": PlaceholderPredictor(), "model_name": "Test model", "data_source": "synthetic_test",
        "metrics": {"Naive lag_1": {"mae": 1.0, "rmse": 1.0}},
        "known_store_ids": ["North"], "known_product_ids": ["all_products"],
        "product_categories": {"all_products": ["general"]},
        "feature_columns": ["lag_1", "lag_7"],
    }, artifact)
    monkeypatch.setenv("RETAILIQ_MODEL_PATH", str(artifact))

    app = AppTest.from_file("dashboard.py", default_timeout=30).run()
    app.session_state["retailiq_forecast_busy"] = True
    page = app.radio[0].set_value("Demand Forecasting").run()
    assert not page.exception
    submit = next(button for button in page.button if button.label == "Create forecast")
    assert submit.disabled


def test_studio_training_form_runs_through_progress_updates(tmp_path, monkeypatch):
    import ml_studio

    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "studio.sqlite"))
    monkeypatch.setattr(ml_studio, "STUDIO_ARTIFACT_ROOT", tmp_path / "studio-artifacts")
    monkeypatch.setattr(ml_studio, "STUDIO_OUTPUT_ROOT", tmp_path / "studio-plots")
    app = AppTest.from_file("dashboard.py", default_timeout=30).run()
    app.session_state["retailiq_studio_owner_id"] = "f" * 32
    page = app.radio[0].set_value("ML Studio").run()
    validate = next(button for button in page.button if button.label == "Validate dataset")
    page = validate.click().run()
    assert not page.exception

    models = next(item for item in page.multiselect if item.label == "Models to compare")
    page = models.set_value(["Naive lag_1"]).run()
    features = next(item for item in page.multiselect if item.label == "Feature groups")
    page = features.set_value(["Recent sales (lag 1)"]).run()
    train = next(button for button in page.button if button.label == "Train and compare models")
    page = train.click().run()

    assert not page.exception
    assert any("Training completed." in item.value for item in page.success)
    assert page.get("progress")
