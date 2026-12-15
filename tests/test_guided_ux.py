import pandas as pd
from streamlit.testing.v1 import AppTest

from exports import analytics_summary, dataframe_csv, model_comparison, prediction_report
from retailiq_guide import next_action


def test_rule_based_guide_recommends_next_unfinished_step_from_state():
    label, _ = next_action("Help Center", {})
    assert label == "Upload a dataset"

    state = {
        "has_upload": True, "studio_validated": True, "has_run": True,
        "has_active_model": True, "has_prediction": True,
    }
    label, description = next_action("Help Center", state)
    assert label == "Export the prediction"
    assert "available" in description


def test_export_helpers_use_passed_filtered_metrics_and_forecast_result():
    source_rows = pd.DataFrame({"date": ["2026-01-01"], "units": [4]})
    metrics = {"units_sold": 4, "revenue": None, "metric_status": {"revenue": "unsupported"}}
    summary = analytics_summary(metrics, dataset_name="Selected", row_count=len(source_rows))
    comparison = model_comparison(
        {"KNN": {"mae": 2.0, "rmse": 3.0}},
        {"KNN": {"mae": 1.5, "rmse": 2.5}}, {"KNN": 20.0},
        {"KNN": {"total_fit_seconds": 0.2}},
    )
    report = prediction_report(
        {"predicted_units": 8.5, "model_name": "KNN", "data_source": "synthetic_demo"},
        {"date": "2026-01-02", "store_id": "series-a", "product_id": "all_products", "category": "all_products"},
    )

    assert b"2026-01-01" in dataframe_csv(source_rows)
    assert summary.loc[summary.metric == "revenue", "status"].iloc[0] == "unsupported"
    assert comparison.iloc[0]["validation_mae"] == 1.5
    assert comparison.iloc[0]["holdout_mae"] == 2.0
    assert report.iloc[0]["predicted_units"] == 8.5
    assert report.iloc[0]["forecast_series"] == "series-a"


def test_all_eight_pages_render_and_help_center_is_in_navigation(tmp_path, monkeypatch):
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "retailiq.sqlite"))
    monkeypatch.setenv("RETAILIQ_COPILOT_INDEX_PATH", str(tmp_path / "copilot_knowledge.sqlite"))
    app = AppTest.from_file("dashboard.py", default_timeout=45).run()
    assert not app.exception
    assert "Help Center" in app.radio[0].options

    for page_name in app.radio[0].options:
        page = app.radio[0].set_value(page_name).run()
        assert not page.exception, f"{page_name}: {[exception.message for exception in page.exception]}"

    analytics_page = app.radio[0].set_value("Sales Analytics").run()
    assert len(analytics_page.get("download_button")) >= 2
    evaluation_page = app.radio[0].set_value("ML Evaluation").run()
    assert len(evaluation_page.get("download_button")) >= 1
    evaluation_page.session_state["retailiq_last_prediction"] = {
        "request": {"date": "2026-01-02", "store_id": "demo", "product_id": "all_products", "category": "general"},
        "result": {"predicted_units": 4.0, "model_name": "Naive lag_1", "data_source": "synthetic_demo"},
    }
    forecast_page = evaluation_page.radio[0].set_value("Demand Forecasting").run()
    assert len(forecast_page.get("download_button")) >= 1

    help_page = forecast_page.radio[0].set_value("Help Center").run()
    assert any("RetailIQ Guide" in item.value for item in help_page.header)
    assert any("RetailIQ Assistant" in item.value for item in help_page.subheader)
    assert any(item.label == "Ask RetailIQ" for item in help_page.text_input)
    assert any(button.label == "Clear conversation" for button in help_page.button)
    suggested = next(button for button in help_page.button if button.label == "Show my top products by revenue")
    help_page = suggested.click().run()
    assert len(help_page.session_state["retailiq_copilot_history"]) == 1
    assert help_page.session_state["retailiq_copilot_history"][0]["artifacts"]
    clear_button = next(button for button in help_page.button if button.label == "Clear conversation")
    help_page = clear_button.click().run()
    assert help_page.session_state["retailiq_copilot_history"] == []
    help_page.session_state["retailiq_copilot_history"] = [{"question": "old dataset question", "tool_names": ["business_kpis"]}]
    help_page.session_state["retailiq_copilot_dataset_id"] = "previous-dataset"
    help_page = help_page.run()
    assert help_page.session_state["retailiq_copilot_history"] == []
    next_action_button = next(button for button in help_page.button if button.label == "Validate forecasting fields")
    help_page = next_action_button.click().run()
    assert help_page.radio[0].value == "Dataset Manager"

    overview = help_page.radio[0].set_value("Business Overview").run()
    demo_button = next(button for button in overview.button if button.label == "Try the forecasting demo")
    demo_page = demo_button.click().run()
    assert demo_page.radio[0].value == "ML Studio"
    assert demo_page.session_state["retailiq_active_dataset"] == "forecast_demo"


def test_external_tool_selection_requires_unchecked_user_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("RETAILIQ_DB_PATH", str(tmp_path / "retailiq.sqlite"))
    monkeypatch.setenv("RETAILIQ_COPILOT_INDEX_PATH", str(tmp_path / "copilot_knowledge.sqlite"))
    monkeypatch.setenv("RETAILIQ_COPILOT_ALLOW_EXTERNAL_CONTEXT", "true")
    monkeypatch.setenv("RETAILIQ_COPILOT_PROVIDER", "openai_compatible")
    monkeypatch.setenv("RETAILIQ_COPILOT_BASE_URL", "https://provider.example/v1")
    monkeypatch.setenv("RETAILIQ_COPILOT_MODEL", "test-model")
    monkeypatch.setenv("RETAILIQ_COPILOT_API_KEY", "test-key")
    monkeypatch.setenv("RETAILIQ_COPILOT_LLM_TOOL_SELECTION", "true")
    app = AppTest.from_file("dashboard.py", default_timeout=45).run()
    page = app.radio[0].set_value("Help Center").run()
    consent = next(item for item in page.checkbox if "I consent to sending my question" in item.label)
    assert consent.value is False


def test_navigation_and_theme_styles_are_adaptive():
    from dashboard import GUIDED_STEPS

    assert len(GUIDED_STEPS) == 7
    assert {destination for _, destination in GUIDED_STEPS} >= {
        "Dataset Manager", "Data Quality", "Business Overview", "ML Studio",
        "ML Evaluation", "Demand Forecasting",
    }
    style_source = open("dashboard.py", encoding="utf-8").read()
    assert "var(--secondary-background-color)" in style_source
    assert "var(--text-color)" in style_source
    assert "@media (max-width: 720px)" in style_source
    assert 'data-testid="stBaseButton-primaryFormSubmit"' in style_source
    assert 'data-testid="stAlertContainer"' in style_source
    assert 'data-testid="stMultiSelect"' in style_source
