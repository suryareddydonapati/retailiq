# Changelog

## v2.1.0 — Local portfolio release (2026-12-15)

- Adds a read-only assistant with cited documentation, session-aware analytics, bounded tool calls and optional turn-based local voice. The v2.0.0 baseline remains unchanged.
- The maintainer deferred physical microphone acceptance for this release. Live capture, permission grants, hardware transcription and text fallback after denial remain unverified. See the [manual check](COPILOT.md#microphone-setup-and-manual-check).
- Recorded verification from December 14 included **131 passed, 18 warnings** in the full suite and **14/14** in the subsequent cleanup checks. Agent planning scored 38/38, retrieval evidence 25/25, held-out routing 24/24 and mocked voice questions 40/40. Synthetic speech and playback checks do not establish live microphone accuracy.
- Release preparation changed documentation only. The earlier phase notes below describe their respective checkpoints.

## Public portfolio cleanup (2026-12-14)

- Reworked the README for public readers with setup, training, launch, architecture, maintainer, AI-assistance attribution, evaluation limits, and UCI data provenance.
- Updated user-facing Help Center assistant labels without changing its tools, routing, data access, or response behavior.
- Removed internal session handoff, private publication, and machine-specific restore documents.
- Expanded ignore rules for local data, databases, credentials, model files, generated output, backups, and developer-local settings.
- Cleanup verification: the affected Help Center UI suites passed **14/14**; `git diff --check` passed. The last full-suite result remains **131 passed, 18 warnings** from the V2.1 final-verification checkpoint.
- V2.1.0 was untagged at cleanup because real microphone permission and hardware transcription remain unverified. The V2.0.0 tag remains unchanged.
- No application features or prediction behavior changed.

## V2.1 Phase 1 — RetailIQ Assistant foundation (in development)

- Created a separate `retailiq-v2.1-copilot` branch from the verified V2.0.0 release commit.
- Added a read-only text assistant to Help Center, backed by existing analytics helpers and current session/model summaries.
- Added an aggregate allowlist for supported business KPIs, dataset size/date coverage, matching forecast readiness, and model holdout evaluation. Unsupported and missing values remain explicitly unavailable.
- Added a provider-independent LLM protocol and optional OpenAI-compatible adapter using the Python standard library. External context sharing is off by default and requires explicit server environment configuration; only an approved summary is sent.
- Added safe local behavior for unavailable providers and blocked credential/path-like prompts and unsupported breakdowns. Raw rows, upload filenames, source columns, paths, and artifacts are excluded from provider context.
- Added focused tests for data access, answer grounding, privacy, opt-in configuration, and provider failures. No additional dependencies.
- Phase 1 excludes voice, full RAG, autonomous actions, and changes to the existing prediction workflow.

## V2.1 Phase 2 — Response grounding and local knowledge retrieval (in development)

- Checkpointed Phase 1 on `retailiq-v2.1-copilot` at `61fcaab`.
- Added a strict structured provider response contract and deterministic checks for metric keys/values, numeric claims, exact documentation quotations, source references, malformed payloads, and unsupported content. Invalid provider responses fall back to verified local text.
- Added a modular Markdown chunking and retrieval pipeline with an explicit allowlist containing only `docs/COPILOT_KNOWLEDGE.md`.
- Added local sparse TF-IDF unigram/bigram vectors plus a small TruncatedSVD latent semantic embedding with hybrid cosine retrieval. SQLite stores vectors, metadata, stable content-derived IDs, and corpus fingerprints; rebuilds are transactional and idempotent. The default index is ignored by Git and is rebuilt locally when stale.
- Integrated separate data and documentation routes in the Help Center chat. Answers identify verified application data, cited documentation, or unavailable information.
- Added 25 retrieval evaluation questions with expected evidence plus tests for retrieval quality, numeric grounding, prompt injection, privacy filtering, source citations, rebuild behavior, provider contract handling, and fallback.
- Reused the pinned scikit-learn and SQLite standard library; no dependency changes.
- Verification: 25/25 evaluation questions retrieved expected evidence in the top three; sentence reranking selected evidence for 25/25. Focused UI, analytics, API, backend reliability, privacy, assistant, and RAG tests: **50 passed, 14 warnings** (the existing Starlette deprecation and MLP convergence warnings).
- Voice, private/raw data indexing, full general-purpose RAG, autonomous actions, and complex agent orchestration remain out of scope.

## V2.1 Phase 3 — Dynamic read-only business tools (in development)

- Added a typed, fixed registry for KPIs, product rankings, sales trends, category comparisons, data quality and forecast readiness, model comparison, the current session forecast, and approved RAG retrieval.
- Reused existing KPI, filtering, quality, category, and daily-sales analytics. Tool inputs reject unexpected fields, bound filter/result sizes, validate dates, and execute at most one approved function per user turn.
- Added deterministic phrase routing with exact active-data filters, local tables/charts, bounded results, and unavailable responses for missing values. Added optional schema-only provider selection, disabled by default; the selector receives no dataset values and cannot expand the local tool allowlist.
- Kept business metrics and consumer documentation as separate routes. Limited model names and forecast outputs to approved values, and prevented raw customer fields, private paths, and credentials from appearing in tool results.
- Added a separate 36-question tool evaluation fixture and focused tests for selection, calculations, filters, unsupported requests, privacy, provider failures, and RAG continuity. No new dependencies.
- Verification at the Phase 3 checkpoint: the 36-question routing/evidence set passed **36/36**. assistant, RAG, UI, analytics, API, backend reliability, and privacy regression tests passed **59/59** with 14 existing Starlette deprecation and MLP convergence warnings.
- Voice, full RAG over arbitrary documents, write tools, autonomous actions, and multi-agent orchestration remain out of scope.

## V2.1 Phase 4 — Bounded single-agent orchestration (in development)

- Added a modular local state machine that plans and runs up to three validated calls through the existing eight-tool registry, routes between live business data and approved documentation, and presents exact tool results with their tables, charts, and citations.
- Added grounded multi-tool cases for KPI plus trend questions, revenue and units comparisons, product plus category rankings, and model comparison plus definitions. Follow-up resolution uses only the last bounded user question and approved tool names; it does not treat previous assistant output as instructions.
- Added session-persistent chat, direct-submit suggested questions, actual planning/execution/synthesis status updates, a conversation reset, and active-dataset change detection that clears old history and consent.
- Added an unchecked per-session consent control before provider requests. External selection remains schema-only; the provider can select only one locally validated tool and receives no active dataset values. External AI remains disabled by server configuration by default.
- LangGraph was not included in the tested environment; the fixed sequential workflow uses a small explicit state machine and adds no dependencies.
- Added a separate 38-scenario agent evaluation for multi-tool plans, follow-ups, dataset context changes, unsupported requests, numerical grounding, privacy, and provider failures. Existing Phase 2 RAG and Phase 3 business-tool evaluations remain covered by regression tests.
- Voice, write tools, autonomous actions, and broad multi-agent orchestration remain out of scope.
- Verification: the focused Phase 4 regression suite, including prior assistant, business-tool, RAG, UI, analytics, API, backend reliability, and privacy tests, passed **67/67** with 14 existing warnings. All **38/38** agent scenarios and all **25/25** RAG evidence questions passed.

## V2.1 Phase 5 — Turn-based local voice assistant (in development)

- Audited held-out phrasing and chained follow-ups before voice work. The audit exposed quantity/category aliases, model/documentation combinations, and current-forecast routing gaps; expanded the deterministic routing and follow-up plan, retaining the existing tool allowlist and three-call bound.
- Added a local-first audio adapter module with provider protocols, bounded PCM WAV decoding, mono 16 kHz resampling, lazy MLX Whisper support from an explicitly configured local model directory, and temporary-file macOS speech synthesis converted to browser WAV. Voice clips are limited to 30 seconds/2 MiB and are not persisted as recordings.
- Added Help Center Text/Voice switching, microphone capture, explicit transcription, editable transcript submission through the existing agent, written answer artifacts, local “Speak answer” playback/replay, and dataset/reset cleanup. Missing local model or speech capability produces an actionable error while text remains available.
- Added optional `requirements-voice-macos.txt`; core dependencies and external-provider defaults are unchanged. Documented model size, setup commands, architecture and real-audio limitations in `docs/COPILOT.md`.
- Added 40 voice-path evaluation scenarios and targeted mocked-provider checks for audio limits, resampling, transcription/agent integration, follow-ups, unsupported requests, privacy and TTS behavior. Voice evaluations remain separate from earlier RAG and agent fixtures.
- Verification: optional MLX Whisper dependencies installed successfully on Python 3.11 arm64/macOS; `pip check` reported no broken requirements. The 85 MB local model folder loaded from disk. Local `say` → WAV → MLX transcription smoke test completed; a static RetailIQ vocabulary prompt transcribed the generated “RetailIQ reports revenue, MAE and RMSE” phrase correctly. All **40/40** voice scenarios passed; the held-out routing audit, prior 38-scenario agent evaluation and 25-question RAG evaluation passed. Phase 5 full suite was **130 passed, 18 warnings**. Microphone hardware is not covered.

## V2.1 Phase 6 — Final verification and release checkpoint

- Added a static RetailIQ/domain vocabulary prompt to local Whisper. On a synthetic spoken sample, “RetailIQ reports revenue, MAE and RMSE” transcribed with those terms; this is a single sample, not a general accuracy score.
- Browser verification confirmed active-data KPI response, a cited RAG answer, multi-tool trend tables/charts, editable transcript submission, a follow-up resolved from conversation memory, local WAV generation, playback and replay. A form submission issue found during manual UI verification was fixed.
- One synthetic-audio timing sample on the MacBook Air M4: TTS **583 ms**, STT **1,449 ms**, local grounded tool response **4 ms**. These measurements are single samples and exclude microphone capture time; they are not p95 or production latency benchmarks.
- Automated evaluation targets: held-out routing **24/24**, voice question set **40/40**, existing agent **38/38**, RAG evidence **25/25**.
- Final full-suite run: `python -m pytest -q` — **131 passed, 18 warnings**. Warnings are existing Starlette deprecation and scikit-learn MLP convergence warnings.
- Microphone hardware capture and browser/OS permission acceptance were not performed. The native Record control rendered, and the manual instructions are in `docs/COPILOT.md`. The maintainer subsequently deferred these checks for the local release.
- V2.0.0 tag remains unchanged. Phase 6 ended before tagging.

## V2.0.0 — Stable portfolio release baseline (2026-11-26)

- Consolidated the current setup, architecture, V1.7 real-world benchmark, privacy boundary, and V1.8 guided workflow into the release README.
- Added an interview walkthrough and documented the publication review boundary. No source publication was performed.
- Hardened ignore rules for Streamlit secrets and local key files. Verified version-pinned dependencies with `pip check`.
- Browser checks caught Streamlit's default red primary accents and low-contrast dark-theme info banners. Primary and form-submit buttons/model chips now use the blue palette; info banners use theme-aware surfaces/text. Verified in both light and dark themes.
- Manually verified the workflow with the 300-row sample upload: the dataset became active, analytics read all 300 original rows and left revenue unavailable, and forecasting validation prepared 300 daily rows. Separately trained all four models on the 2,700-row synthetic forecasting demo, activated the selected MLP, received a FastAPI forecast of 119.9 units for 2024-06-19, and downloaded the matching prediction CSV. Synthetic workflow metrics are not real-world results.
- Reverified the V1.7 evaluation JSON against the UCI-derived daily file: 1,067,371 source rows, 1,010,534 retained transactions, 739 all-country daily observations (2009-12-01 to 2011-12-09), CC BY 4.0. Holdout RF MAE 6,339.19 units/day, RMSE 10,056.16; naive MAE 11,948.01; 46.94% MAE improvement. Saved UCI MLP converged at iteration 869/1,000. This is one rolling one-day-ahead aggregate-series evaluation, not a production accuracy claim.
- Verified the saved dataset/model artifacts and SQLite databases locally; integrity checks report `ok`. The default synthetic artifact and saved UCI run artifacts load in the pinned environment. Local runtime assets remain ignored by Git.
- Verification: `python -m pytest -q` — **80 passed, 18 warnings**. Warnings remain the upstream Starlette deprecation and MLP iteration-limit warnings from tests; none were hidden.
- No GitHub remote push or public publication was performed.

## V1.8 development — Guided intelligence and processing feedback (2026-11-26)

- Added a blue, white, charcoal, and emerald visual system using Streamlit theme variables, accessible native controls, responsive spacing, and consistent KPI cards.
- Preserved all seven original pages, added a rule-based Help Center, and linked the Upload → Validate → Analyze → Train → Evaluate → Predict → Export journey with functional page navigation.
- Added beginner-friendly ML Studio model explanations and optional advanced settings, plus a one-click entry to the retained small synthetic forecasting demo.
- Added actual filtered-row and KPI exports, model comparison exports, and a CSV report of the last successful forecast request and response.
- Added elapsed-time status feedback for uploads, forecasting validation, analytics/chart preparation, model readiness, training, activation, and forecasts. Long operations use indeterminate status/spinners where internal progress is not measurable.
- Added an ML Studio progress bar that advances only when validation fits, holdout evaluations, and saved results actually complete.
- Added session-local upload parsing and analytics caches. Workbook sheet names are part of upload identity; replacing a file clears its old forecasting preview and activates the new dataset only after successful parsing.
- Added per-session in-flight guards for validation, training, activation, and forecast submissions; reused Streamlit's theme-aware feedback components.
- Regression tests cover all eight page routes, Help Center recommendations and navigation, demo navigation, actual export data, completed training milestones, session cache isolation/reuse, and disabled forecast submission while busy.
- Verification: `python -m pytest -q` — **80 passed, 18 warnings**. Warnings are the existing upstream Starlette deprecation and MLP convergence warnings at the configured 600-iteration limit; none were suppressed.

## V1.7 development — Real-world model evaluation (2026-11-26)

- Added the official UCI Online Retail II source, attribution, workbook checksum, cleaning report, and a canonical daily total across all countries. No physical stores or product forecasts are inferred.
- Added repeatable preparation and evaluation scripts, actual row-quality counts, chronological holdout results, per-model fit time, baseline improvement, residual summaries, and an ML Evaluation benchmark panel.
- Exposed UCI Online Retail II as an ML Studio dataset while keeping existing synthetic datasets and the shared V1.6 model intact.
- Fixed model fingerprint verification for integer-valued targets after SQLite stores them as floating-point values; added regression coverage for this activation case.
- Verified Studio training, activation, and FastAPI prediction on the UCI series. MLP reached its 600-iteration cap, then converged in 869 iterations with a 1,000-iteration limit.
- Verification: `python -m pytest -q` — **71 passed, 18 warnings**. Warnings are the existing upstream Starlette deprecation and 600-iteration MLP warnings in older test configurations.
- See `docs/REAL_WORLD_EVALUATION.md` for methodology, actual results, assumptions, and limitations.

## V1.6.0 — Dynamic ML Studio (2026-11-25)

- Added a consumer-facing ML Studio for dataset selection, forecasting-readiness checks, feature choices, bounded KNN/Random Forest/MLP settings, and naive-baseline comparison.
- Added chronological training and validation with a separate untouched holdout, MAE/RMSE reporting, interactive comparison charts, and saved run history.
- Added run-specific model artifacts, activation checks, dataset compatibility checks, and FastAPI prediction support for an activated Studio model.
- Preserved CSV, Excel, and structured JSON uploads, the synthetic retail business dataset, existing forecasting demo, saved models, evaluation artifacts, analytics, and consumer privacy improvements.
- Verification: `python -m pytest -q` — **69 passed, 18 warnings**. Warnings comprise upstream Starlette deprecation and MLP convergence warnings.
- Git release tag: `v1.6.0` (the release commit remains available in Git history).
- Known limitations: Studio run history is scoped to an ephemeral Streamlit session ID; there is no durable user identity or retention cleanup. Studio inputs are limited to 50,000 rows and selected categorical features to 100 distinct values. MLP convergence warnings may occur. This application has not been established as production-grade or multi-tenant secure.

## V1.2 preparation (dataset-management branch)

- Added a non-persistent Streamlit dataset manager for the synthetic demo and CSV preview.
- Added common retail-header mapping, in-memory validation/cleaning summary, forecast-readiness check, source fingerprint, and downloadable normalized CSV header template.
- Added six clearly synthetic CSV fixtures for normal and failure-path practice.
- Added upload unit tests and architecture, walkthrough, dataset, restore, debugging, and exercise documentation.
- Created a verified V1 archive outside the repository before edits; tagged commit `c3416596c58a95dd02fa36710796fcae6ca48896` as `v1.0-baseline` and created branch `feature/dataset-management`.
- Did not change the training selection, prediction validation, lag-input design, model artifact writing, database transaction behavior, or other reliability exercises.

## V1 baseline

- Local-first Streamlit UI and FastAPI routes for health, prediction, and evaluation metrics.
- SQLite tables for sales, model runs, and predictions.
- Chronological comparison of naive lag 1, KNeighborsRegressor, RandomForestRegressor, and MLPRegressor.
- Synthetic demo data and an existing normalized-sales/transaction loading path.
- Baseline source commit: `c3416596c58a95dd02fa36710796fcae6ca48896`.
