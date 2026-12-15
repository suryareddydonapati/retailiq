# RetailIQ

RetailIQ is a local-first retail analytics and daily-sales forecasting application built with Streamlit, FastAPI, scikit-learn and SQLite. It includes a read-only, grounded assistant in the Help Center.

**v2.1.0 · Local portfolio release · December 15, 2026**

The project maintainer deferred physical microphone testing. Live capture, browser and macOS permissions, transcription from hardware and text fallback after denial remain unverified. Use text mode for a reproducible demo. Run RetailIQ locally with trusted data.

[Install](#setup) · [Launch](#launch-locally) · [Architecture](docs/PROJECT_ARCHITECTURE.md) · [Eight-minute demo](docs/INTERVIEW_DEMO.md) · [Release notes](docs/CHANGELOG.md)

## What it does

- Eight dashboard pages: Business Overview, Dataset Manager, Sales Analytics, Data Quality, ML Studio, ML Evaluation, Demand Forecasting, and Help Center.
- A guided Upload → Validate → Analyze → Train → Evaluate → Predict → Export workflow, with rule-based contextual guidance and real processing status.
- Analytics on original CSV, Excel, and structured JSON data. Forecast validation operates on a separate normalized copy.
- Chronological model selection and untouched holdout evaluation for a naive lag baseline, KNN, Random Forest, and MLP.
- Per-session model history and activation, validated FastAPI predictions, and CSV exports of filtered analytics, model comparisons, and predictions.
- Clearly labeled synthetic practice datasets and a separately recorded UCI Online Retail II benchmark.
- A text and optional turn-based voice assistant that answers from active-session KPIs, forecasts, evaluation summaries, approved RetailIQ documentation and eight validated read-only tools.

The app does not invent physical stores or product-level forecasts for UCI Online Retail II. Voice recording is optional and local; no external speech service is configured.

## Technology and architecture

| Area | Technology / responsibility |
|---|---|
| Dashboard | Streamlit 1.52.2, theme-aware CSS, Plotly 6.7.0 |
| API | FastAPI 0.123.0, Pydantic 2.12.5, Uvicorn 0.38.0 |
| Forecasting | Python 3.11, pandas, NumPy, scikit-learn pipelines, joblib |
| Storage | Local SQLite for sales, predictions, and session-scoped Studio runs |
| Data preparation | `data/clean.py`, `data/uploads.py`, `data/uci_online_retail_ii.py` |
| Training and features | `train.py`, `features.py`, `ml_studio.py`, `evaluate.py` |
| Product interface | `dashboard.py`, `analytics.py`, `retailiq_guide.py`, `exports.py`, `ui_feedback.py` |
| Assistant | `copilot/agent.py` bounded state machine; `copilot/tools.py` typed eight-tool registry; `copilot/grounding.py` validated claims; `copilot/rag.py` and `copilot/knowledge.py` approved docs only |
| Optional local voice | `copilot/voice.py`; MLX Whisper on Apple Silicon for STT, macOS `say`/`afconvert` for speech playback |

```mermaid
flowchart LR
  U[CSV / Excel / JSON or demo] --> D[Dataset manager and validation]
  D --> A[Analytics on original columns]
  D --> F[Normalized daily-series copy]
  F --> T[Chronological train / validation / holdout]
  T --> M[Naive / KNN / Random Forest / MLP]
  M --> R[Session model registry and evaluation]
  R --> P[FastAPI prediction service]
  P --> S[(SQLite prediction history)]
  A --> UI[Streamlit dashboard and CSV exports]
  R --> UI
  UI --> C[assistant turn state machine]
  V[Microphone recording] --> STT[Local MLX Whisper]
  STT --> C
  C --> PLAN[Deterministic intent planner]
  PLAN --> TOOLS[Eight typed read-only tools]
  TOOLS --> B[Active session analytics and model results]
  TOOLS --> K[Approved RetailIQ docs index]
  B --> G[Grounded local synthesis]
  K --> G
  G --> UI
  UI --> TTS[Optional local macOS speech]
  LLM[Optional external LLM tool selector] -. explicit consent, question + public schemas .-> PLAN
```

The assistant's normal planner and answer synthesis are deterministic local application code: they route to approved functions, validate parameters, and present their verified results. RAG is a separate local search over explicitly approved consumer-facing RetailIQ documentation. An optional external LLM can select among the public tool schemas only when configured and the user gives per-session consent; it does not calculate metrics, see dataset summaries, or write to the database. Voice audio and local speech recognition never go to that provider. The optional LLM integration is disabled by default.

## Real-world evaluation and provenance

The saved benchmark uses the official [UCI Online Retail II dataset](https://archive.ics.uci.edu/dataset/502/online+retail+ii), Chen (2012), DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute UCI and the source when redistributing its derived data. The source workbook contains **1,067,371 transaction rows**, dated **2009-12-01 through 2011-12-09**. After documented duplicate, cancellation, and invalid-row handling, **1,010,534 transactions** contribute to **739 daily observations**. The target is one all-country daily units total, not sales by store or product.

| Model | Holdout MAE (units/day) | Holdout RMSE | MAE improvement vs naive |
|---|---:|---:|---:|
| Naive lag 1 | 11,948.01 | 15,110.34 | 0.00% |
| KNN | 6,922.46 | 10,868.92 | 42.06% |
| Random Forest (selected on validation) | **6,339.19** | **10,056.16** | **46.94%** |
| MLP | 8,572.00 | 12,738.67 | 28.26% |

The untouched holdout contains 147 later dates, beginning 2011-07-16. The selected Random Forest's mean residual was +564.10 units and its maximum absolute residual was 71,768.94 units. These historical results describe one retailer's aggregate series and do not guarantee future or other-business performance. The evaluation is a rolling one-day-ahead test, not a recursive long-horizon forecast. Cleaning assumptions, exact row-quality counts, model timings, and residual data are documented in [`docs/REAL_WORLD_EVALUATION.md`](docs/REAL_WORLD_EVALUATION.md).

The MLP uses scikit-learn's L-BFGS optimizer. At the saved benchmark's 1,000-iteration limit, it converged after 869 iterations. The automated suite still emits the known MLP convergence warning in tests configured with a 600-iteration limit; warnings are not suppressed.

### Assistant evaluation

The final V2.1 verification retained the earlier **38/38** agent-planning and **25/25** RAG evidence scenarios, passed a separate **24/24** held-out routing set and **40/40** mocked voice transcript scenarios. The complete test suite passed **131 tests with 18 warnings** (the existing Starlette deprecation and scikit-learn MLP convergence warnings). These are application and mocked-audio evaluations, not broad speech accuracy benchmarks.

One local synthetic-speech timing sample measured about **0.58 s** for `say` TTS, **1.45 s** for MLX Whisper transcription and **4 ms** for grounded tool response on the MacBook Air M4. The recognizer correctly transcribed “RetailIQ reports revenue, MAE and RMSE” after adding a static product/metrics vocabulary prompt. These single-sample figures do not establish latency distributions or real-microphone accuracy. The model folder is about **85 MB**; the optional install also pulls runtime dependencies, including a **138.5 MB Torch wheel** in the tested environment. See [`docs/COPILOT.md`](docs/COPILOT.md) for reproducible setup and limitations.

## Setup

Install Git and Conda, then open a terminal in the cloned repository. The tested environment uses Python 3.11.

```bash
conda create -n retailiq python=3.11 -y
conda activate retailiq
python -m pip install -r requirements.txt
python -m pip check
```

The direct dependencies are version-pinned in [`requirements.txt`](requirements.txt). The application is local-first; installing dependencies does not download a dataset.

Optional local voice on Apple Silicon (Python 3.11+, compatible recent macOS) adds `mlx-whisper==0.4.3` from [`requirements-voice-macos.txt`](requirements-voice-macos.txt). See the separate opt-in download steps in [`docs/COPILOT.md`](docs/COPILOT.md); the main `requirements.txt` is unchanged.

## Launch locally

The API needs a model artifact. A clean checkout can create a clearly synthetic model for the demo:

```bash
python train.py --source synthetic
```

Then run the API and dashboard in two terminals, each activated into the same environment and repository directory:

```bash
uvicorn api:app --reload --port 8000
```

```bash
streamlit run dashboard.py --server.port 8501
```

To start the dashboard with the already downloaded local voice model, set its folder for that process:

```bash
RETAILIQ_VOICE_MODEL_PATH="$PWD/data/voice/whisper-tiny" streamlit run dashboard.py --server.port 8501
```

Open <http://localhost:8501>. The API health endpoint is <http://127.0.0.1:8000/health>; development API documentation is at <http://127.0.0.1:8000/docs>. Never use `--reload` for a public deployment.

## Interview demonstration

Follow [`docs/INTERVIEW_DEMO.md`](docs/INTERVIEW_DEMO.md). The eight-minute walkthrough includes the text assistant, RAG citation, a grounded multi-tool follow-up, and an optional voice example on prechecked hardware. Clearly label the built-in business and forecasting demo data as synthetic. The UCI benchmark is a separate historical evaluation.

## RetailIQ Assistant

The V2.1 assistant is read-only and integrated with Help Center. Text interaction works locally by default. Optional local voice input uses MLX Whisper on Apple Silicon, and macOS `say` provides local spoken answers. Voice dependencies and model weights are optional; see [`docs/COPILOT.md`](docs/COPILOT.md). External AI is disabled by default.

## Verification

Use the project environment and run:

```bash
python -m pytest -q
```

The latest recorded release verification and warning count are in [`docs/CHANGELOG.md`](docs/CHANGELOG.md). The checks cover data cleaning and uploads, chronological training, model activation and prediction, API validation/reliability/privacy, dashboard pages, loading feedback, contextual help, and exports.

## Data, models, and privacy

- The UCI-derived daily CSV, evaluation JSON, residual CSV, and quality summary are versioned. The original workbook and ZIP are ignored under `data/raw/`.
- Synthetic business data and forecasting data are fictional and are labeled as such in the interface.
- Local databases, trained artifacts, generated plots, uploads, credentials, and Streamlit secrets are excluded by `.gitignore`. They are not included in a source-only Git checkout.
- The dashboard does not show local paths, source code, server logs, API keys, or stack traces. Production API mode can disable API docs and require a server-side API key using `RETAILIQ_ENV=production` and `RETAILIQ_API_KEY`.
- There is no user login, durable tenant identity, rate limiting, encrypted storage, or retention cleanup. Session IDs are not an authorization boundary. **Do not deploy this application for untrusted customers or sensitive data.**

## Maintainer and development

**Maintainer:** Donapati Surya Reddy.

AI-assisted development tools were used during parts of implementation and documentation. The maintainer reviewed the changes and verification results; automated checks and evaluation figures are reported as measured. No AI tool is the project maintainer or runtime dependency.

## License

Copyright © 2026 Donapati Surya Reddy. RetailIQ's original code and documentation are available under the [MIT License](LICENSE).

Third-party dependencies and model weights retain their respective licenses. The [UCI Online Retail II benchmark data](#real-world-evaluation-and-provenance) remains under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [evaluation notes](docs/REAL_WORLD_EVALUATION.md) for the source attribution and transformations.
