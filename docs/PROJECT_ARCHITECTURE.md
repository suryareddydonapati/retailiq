# RetailIQ architecture

RetailIQ v2.1.0 runs locally. Streamlit owns the interactive session, FastAPI serves predictions, and SQLite stores local records. The assistant reads approved results through Python functions.

```mermaid
flowchart TD
  Input[Uploaded file or synthetic demo] --> UI[Streamlit dashboard]
  UI --> Analytics[Original-column analytics]
  UI --> Clean[Validated daily series]
  Clean --> Studio[ML Studio]
  Studio --> Runs[Session models and holdout metrics]
  Runs --> Files[Local model artifacts]
  UI --> API[FastAPI prediction service]
  Files --> API
  API --> DB[(SQLite)]
  Studio --> DB
  UI --> Agent[Read-only assistant]
  Agent --> Tools[Validated tools]
  Tools --> Analytics
  Tools --> Runs
  Tools --> Docs[Approved documentation index]
```

## From data to prediction

1. **Inspect.** Dataset Manager accepts CSV, Excel and structured JSON. Analytics uses original columns. Forecast preparation works on a separate mapping to date, store, product, category and units sold. Inspect missing values and daily coverage before training.
2. **Train.** `features.py` builds calendar features and lagged units using earlier observations. Training pipelines fit preprocessing on training data. Chronological validation selects a candidate and a later holdout measures error. Compare MAE and RMSE with the lag-one baseline.
3. **Serve.** The [setup guide](../README.md#launch-locally) creates a synthetic artifact for the API. ML Studio tracks session runs and model activation separately. Keep the active dataset and model aligned when demonstrating predictions. Load only trusted local model files.
4. **Interpret.** The [UCI benchmark](REAL_WORLD_EVALUATION.md) uses one aggregate daily series. Its scores cannot establish store-level or product-level accuracy.

## Assistant boundaries

`copilot/agent.py` plans up to three calls per turn from eight typed tools. Business questions use session data. Documentation questions retrieve evidence from [approved content](COPILOT_KNOWLEDGE.md). Grounding checks constrain claims to available results. The optional external selector requires configuration and consent and receives the question and public tool schemas.

On Apple Silicon, optional MLX Whisper converts local recordings to editable text. The submitted transcript follows the text workflow. macOS can synthesize the response for playback. The maintainer deferred physical microphone testing for v2.1.0. See [voice setup and limitations](COPILOT.md).

Session identifiers separate application state but provide no user authentication. Keep the services local and use synthetic data for the [demo](INTERVIEW_DEMO.md).
