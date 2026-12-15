# RetailIQ interview demonstration

## Before the interview

For v2.1.0, plan to demonstrate the assistant in **Text** mode. The maintainer deferred physical microphone testing. Skip recording unless the demo machine has been checked separately. If asked about speech recognition, distinguish the synthetic sample from the 40 mocked transcript cases.

From the repository root, activate the pinned environment and generate the local synthetic API artifact if this checkout has no model yet:

```bash
conda activate retailiq
python train.py --source synthetic
```

Start `uvicorn api:app --reload --port 8000` and `streamlit run dashboard.py --server.port 8501` in separate terminals. Confirm `http://127.0.0.1:8000/health` reports ready and open `http://localhost:8501`. For the optional local voice portion on Apple Silicon, follow the model setup in `docs/COPILOT.md` and start Streamlit with `RETAILIQ_VOICE_MODEL_PATH="$PWD/data/voice/whisper-tiny"`. The 900-day forecasting demo is separate from the 6,000-row fictional transaction analytics demo.

## Run of show

| Time | Demonstration | Talking point |
|---|---|---|
| 0:00–0:30 | Business Overview | Point out the active dataset label and distinguish fictional practice data from observed data. |
| 0:30–1:00 | Dataset Manager | Show supported CSV, Excel, and structured JSON uploads. Explain that forecasting validation uses a separate normalized copy. |
| 1:00–1:35 | Choose **Try the forecasting demo** | The app selects its included synthetic daily series and opens ML Studio. No store or product is fabricated from UCI data. |
| 1:35–2:15 | ML Studio validation/readiness | Review the inferred field mapping, chronological partition sizes, and candidate models. |
| 2:15–3:10 | Train and compare | Show actual stage status. The progress bar advances on completed validation, holdout, and save milestones. |
| 3:10–3:50 | ML Evaluation | Point out validation metrics used for selection and the later, untouched holdout metrics. Describe MAE/RMSE in target units. |
| 3:50–4:15 | Activate a saved run | Activation is checked against its registered data and applies only to the current Streamlit session. |
| 4:15–5:05 | Demand Forecasting | Submit a date/series forecast through FastAPI and show the result and request feedback. |
| 5:05–5:25 | Export | Download the prediction report. Mention filtered analytics and model comparison CSV exports. |
| 5:25–7:35 | Help Center assistant | Ask “What is total revenue?” and show verified data. Ask “What does MAE mean?” and point out its RetailIQ documentation citation. Then ask “Show top products by revenue” followed by “What about quantity?” to show session-scoped follow-up routing. If local voice has been manually enabled, switch to Voice, record “What is total revenue?”, review/edit its transcript, submit it, and replay the spoken answer. Describe the local state machine and read-only tools; the optional external LLM can only select a public tool schema after explicit consent. |
| 7:35–8:00 | Close with scope | UCI Online Retail II is a separate aggregate historical benchmark. State the privacy/deployment limits and that this portfolio app is not production-ready. |

## Accurate claims

- Label the click-through demo **synthetic**. Do not quote its scores as real-world evidence.
- The UCI benchmark covers one all-country daily unit total. It is not store-, customer-, or product-level forecasting.
- The UCI Random Forest holdout MAE is **6,339.19 units/day**, compared with **11,948.01** for the naive baseline, on 147 later dates. This is one historical series, not a guarantee.
- The saved UCI activation and FastAPI check returned HTTP 200 and **57.2 units** for 2011-12-10. That was a workflow check, not an accuracy claim.
- Voice latency was measured once on synthetic system-generated speech: about 583 ms TTS, 1,449 ms STT, and 4 ms local tool answer. It is not a statistical latency benchmark. The microphone itself has not been verified as part of the automated run.
- The rule-based local planner and synthesis are not an LLM. RAG is local. External LLM use is optional, disabled by default, and limited to one schema-only tool-selection request after explicit consent.
- Do not claim production security, durable accounts, multi-tenant isolation, or long-horizon forecasting.

## If time is short

Skip workbook upload and advanced controls. Use the built-in synthetic series, show the recorded UCI benchmark separately in ML Evaluation, then finish with activation, forecast, export, and the privacy boundary.
