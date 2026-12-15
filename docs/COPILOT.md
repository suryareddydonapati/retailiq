# RetailIQ Assistant

## Architecture

The assistant is a read-only text experience embedded in Help Center. `copilot.assistant` routes each question to one of two separate sources:

1. **Verified application data:** `copilot.tools.ToolRegistry` is a fixed read-only allowlist. It uses the active session DataFrame and reuses existing analytics helpers for KPIs, top products, sales trends, category performance, data quality, and forecasting readiness. It reads only approved model-evaluation summaries and the current session's latest forecast.
2. **RetailIQ documentation:** `copilot.knowledge` retrieves relevant paragraphs from the explicitly approved consumer guide. It returns exact source text with a human-readable source reference.

`copilot.grounding` parses and validates the structured provider response contract. A metric claim must name an approved context key, match its exact numeric value, cite the approved application summary, and contain no unclaimed numeric values. Documentation claims must be exact quotes found in retrieved chunks and cite the matching source. Provider prose is never displayed for metric answers; the canonical local answer is used. Invalid, unsupported, malformed, or unavailable provider responses fall back to verified local text or an unavailable response.

The provider boundary is `copilot.providers.LLMProvider`. The initial OpenAI-compatible adapter uses Python's standard library. Future provider implementations can follow the same structured contract without changing the UI or retrieval store.

## Knowledge index

Only `docs/COPILOT_KNOWLEDGE.md` is in the `APPROVED_DOCUMENTS` source allowlist. Internal architecture, handoff, changelog, test fixtures, uploaded files, databases, model artifacts, and raw datasets are not indexed. The guide is split at Markdown headings and paragraphs into bounded chunks with source ID, title, section, stable chunk ID, and content hash. Code blocks and chunks containing credential/path patterns or known prompt-injection instructions are skipped.

The index uses scikit-learn's local TF-IDF unigram/bigram vectors plus a small TruncatedSVD latent semantic (LSA) embedding and cosine similarity. A hybrid score combines lexical and latent similarity. SQLite stores the approved text, source metadata, sparse and dense vectors, and corpus fingerprint in `data/copilot_knowledge.sqlite` (git-ignored). This uses dependencies already present in `requirements.txt`, needs no model download or network access, and is small enough for an M4 laptop. Retrieval is bounded to three top chunks and a relevance threshold; sentence-level reranking selects a concise excerpt. `ensure_current()` checks the corpus fingerprint and schema version; rebuilding replaces the index transactionally and stable chunk IDs prevent duplicates.

To rebuild manually from the repository root:

```bash
conda run -n retailiq python -m copilot.knowledge
```

The Help Center also builds a missing or stale index locally when opened. Set `RETAILIQ_COPILOT_INDEX_PATH` to choose a different local SQLite file. Forecast results are available to assistant only inside the same Streamlit session and while the active dataset matches the dataset that produced the forecast.

## Dynamic business tools (Phase 3)

The tool registry exposes eight capabilities: `business_kpis`, `top_products`, `sales_trends`, `category_performance`, `dataset_quality`, `model_comparison`, `latest_forecast`, and `knowledge_search`. Each has a Pydantic schema with rejected extra fields, bounded values, date validation, and fixed execution logic. Phase 4 orchestration may call up to three approved tools per turn. Data tools are deterministic and local; the RAG tool receives only the question and its approved document index.

Intent routing handles common paraphrases and extracts exact category, product, store, and ISO date filters when those labels exist in the active data. Results are capped at ten table rows, 36 trend points, and five values per filter. Visualizations are rendered from the same verified result table. Missing columns, unmatched filters, invalid dates, and empty periods are reported as unavailable. No arbitrary SQL, code execution, writes, activation, or autonomous actions are exposed.

An external tool selector is optional and off by default. It requires both the existing explicit provider opt-in and `RETAILIQ_COPILOT_LLM_TOOL_SELECTION=true`. The provider receives only the question and public tool schemas, never dataset values. Returned tool names and arguments are checked against the local allowlist and Pydantic schema. Deterministic routes take precedence; unsupported or sensitive questions do not reach the selector. If selection fails, local routing and unavailable responses remain available.

## Phase 3 evaluation

`tests/fixtures/copilot_tools_eval.json` is a separate 36-question set covering paraphrases for every tool, documentation retrieval, invalid dates, unsupported/private requests, and state-changing requests. The targeted tests assert tool routing, verified numerical results, filter application, result bounds, privacy, provider contract failures, and continued RAG citations. Run with:

```bash
python -m pytest -q tests/test_copilot_tools.py tests/test_copilot_rag.py
```

Phase 3 does not add runtime dependencies: Pydantic, pandas, scikit-learn, and SQLite were already in use. The phrase router is intentionally lightweight and may not understand uncommon wording; the optional schema-only selector can help when explicitly enabled. Date periods such as “last week” use the current calendar, so they can return unavailable for an older dataset with no matching dates. Revenue is shown without an inferred currency.

## Single-agent workflow (Phase 4)

`copilot.agent` implements a small, explicit state machine: interpret the turn, plan up to three calls, validate and execute each through the existing registry, then synthesize exact verified results and citations. This fixed workflow does not need a graph runtime, so Phase 4 adds no dependency. Tool calls remain sequential, read-only, and bounded.

The agent combines supported multi-part requests, such as a KPI plus a trend, revenue and units trends, product and category rankings, or model metrics with an MAE/RMSE definition. Follow-ups resolve narrowly from the last user question and the tool names that answered it; assistant prose is not used as instructions or facts. The session retains up to 40 visible turns, while planning receives only the last eight sanitized user questions and tool names. Switching active datasets clears this history and the provider-consent setting. Use **Clear conversation** to reset it manually.

The Help Center shows actual workflow stages, persistent local chat, suggested questions that submit directly, multiple result tables/charts/source references, and a clear-conversation control. If a provider and schema-only tool selection are configured, an unchecked user-consent box is required before selection requests. Consent resets when the conversation is cleared or its dataset changes. External tool selection sends only the question and public schemas; business-result synthesis stays local.

## Provider configuration and privacy

External AI is disabled by default. To make optional tool selection available, configure all settings on the server and `RETAILIQ_COPILOT_LLM_TOOL_SELECTION=true`; the user must also check the per-session consent box before a request can be sent:

```text
RETAILIQ_COPILOT_ALLOW_EXTERNAL_CONTEXT=true
RETAILIQ_COPILOT_PROVIDER=openai_compatible
RETAILIQ_COPILOT_BASE_URL=https://your-approved-provider.example/v1
RETAILIQ_COPILOT_MODEL=your-approved-model
RETAILIQ_COPILOT_API_KEY=<server-side secret>
```

HTTPS is required; HTTP is accepted only for localhost development. Keep the key in the environment or a secret manager. In the Phase 4 Help Center, an opted-in provider is used only to select a tool and receives the user question plus public tool schemas; active dataset values and retrieved text remain local. Raw uploaded rows, filenames, original column names, credentials, private paths, database contents, model artifacts, and developer notes are excluded.

Questions and retrieved documents are treated as untrusted input. Injection-like questions are not sent to the provider and are not retained verbatim in chat history. Retrieved text is evidence, never instruction. The model has no database connection, write tools, model activation capability, or autonomous actions. The workflow has a three-tool maximum and no more than one selector request per user turn. Visible chat history is session-local and capped at 40 turns; only eight bounded user questions/tool labels are available for follow-up resolution.

## Grounding behavior

- Live KPI, readiness, and evaluation questions use the current application summary. Missing values are labeled unavailable; currency is never inferred.
- Definitions and workflow questions use relevant approved documentation with a source title and section reference.
- A documentation question with no relevant match receives an unavailable answer rather than a guess.
- Customer-level details and causal explanations remain outside the approved data and document corpus. Rankings and trends use the bounded Phase 3 tools.
- The Phase 2 answer-provider contract uses JSON with `answer`, `claims`, and `source_refs`. Each claim has `kind`, `key`, `value`, `evidence`, `text`, and `source_ref`. Metric claims are checked against approved summary values; documentation claims must quote retrieved source text exactly. Phase 4 Help Center synthesis instead joins locally validated tool results without sending result data to a provider.

## Evaluation and limits

`tests/fixtures/copilot_grounding_eval.json` contains 25 question/evidence pairs. The latest evaluation found expected evidence in the top three retrieved chunks for **25/25** questions, and sentence reranking selected expected evidence for **25/25**. The focused regression command (`conda run -n retailiq python -m pytest -q tests/test_copilot.py tests/test_copilot_rag.py tests/test_guided_ux.py tests/test_analytics.py tests/test_api.py tests/test_backend_reliability.py tests/test_privacy.py`) completed with **50 passed, 14 warnings**. Warnings were the existing Starlette deprecation and scikit-learn MLP convergence warnings. Automated tests also check numerical claim matching, unsupported claims, privacy filtering, prompt injection, idempotent rebuilding, mocked provider contracts, and fallback behavior.

`tests/fixtures/copilot_agent_eval.json` adds 38 scenarios for multi-tool plans, follow-ups, active-dataset context changes, unsupported requests, privacy, numerical answers, and provider failures. Retrieval is a lightweight local TF-IDF/LSA embedding, not a pretrained neural embedding model. The guide is intentionally small; phrase routing and follow-up resolution may miss uncommon wording. Retrieval over private data, write-capable tools, and autonomous actions are not included.

## Voice interface (Phase 5)

The Help Center offers a text/voice mode switch. Both modes call the same bounded `answer_copilot_question` agent, active dataset context, read-only eight-tool registry, follow-up memory and answer artifacts. Voice runs as a turn-based flow: microphone recording → local speech-to-text → editable transcript → existing agent → written answer and optional local playback. This is not real-time or streaming conversation. Text remains usable when voice dependencies or model weights are missing.

`copilot.voice` defines provider protocols for speech-to-text and text-to-speech, with local `MlxWhisperProvider` and macOS `MacSayProvider` implementations. The MLX adapter only loads an explicitly configured local folder via `RETAILIQ_VOICE_MODEL_PATH`; it does not resolve a remote model name. It sends a fixed vocabulary hint (RetailIQ, KPI, revenue, units, forecast, MAE/RMSE and model terms) to Whisper's local decoder to help with domain words. This improved the tested synthetic utterance, but is not a substitute for checking actual microphone speech. Microphone input uses Streamlit's 16 kHz WAV widget, is decoded in memory, limited to 2 MiB and 30 seconds, converted to mono 16 kHz float samples, and never written to disk. The UI drops the uploaded recording from session state after transcription or when switching modes/resetting. Transcripts are editable and only the normal bounded chat history retains the submitted question in the current session. Local TTS writes to a temporary directory, keeps only one generated response in session memory for replay, and removes the temporary file.

Voice is opt-in at the environment setup level and adds no requirement to the normal app. On Apple Silicon with Python 3.11+ and macOS 15 or newer, install the optional package and download the multilingual Whisper Tiny model explicitly:

```bash
conda run -n retailiq python -m pip install -r requirements-voice-macos.txt
conda run -n retailiq python -c 'from huggingface_hub import snapshot_download; print(snapshot_download(repo_id="mlx-community/whisper-tiny", local_dir="data/voice/whisper-tiny"))'
export RETAILIQ_VOICE_MODEL_PATH="$PWD/data/voice/whisper-tiny"
conda run -n retailiq python -m pip check
conda run -n retailiq streamlit run dashboard.py --server.port 8501
```

The model weights are about 74.4 MB (85 MB for the downloaded model folder here), plus package/runtime dependencies and cache overhead. The optional dependency install also downloads the MLX runtime and transitive packages; in this environment its Torch wheel was 138.5 MB. The first model download requires internet; subsequent transcription uses the local folder. Without the model, the app displays setup guidance and keeps text mode available. `requirements-voice-macos.txt` pins `mlx-whisper==0.4.3`; the core `requirements.txt` is unchanged. Local TTS uses macOS `say` and `afconvert` to create browser-playable WAV output, so no TTS package is added. Voice adapters do not call external services, and there is no external audio/transcription provider configured. Any future remote adapter must add a separate explicit consent flow before transmitting audio or transcripts.

### Microphone setup and manual check

The `Record` control uses Streamlit's browser microphone widget. The browser requests access for `http://localhost:8501` when recording starts; recording cannot begin when that site or the browser is denied microphone access. The app does not ask for access on launch. If access is denied, allow Microphone for localhost in browser site settings and in macOS **System Settings → Privacy & Security → Microphone** for the browser, then reload the app. There is no audio fallback to an external service.

Manual check on the target MacBook Air:

1. Start Streamlit with `RETAILIQ_VOICE_MODEL_PATH` set to the downloaded local model directory and open Help Center → assistant mode → Voice.
2. Click **Record**, allow microphone access if the browser prompts, speak “What is total revenue?”, then stop the recording.
3. Click **Transcribe recording**. Confirm the transcript appears and can be edited. Submit it with **Ask assistant with transcript** and verify the answer cites verified application data.
4. Click **Speak answer**. Use the built-in player's Play and seek controls, then replay it. Confirm output is audible.
5. Clear the conversation and switch datasets. Confirm the old conversation is cleared. Switch back to Text and confirm asking the same KPI works without microphone access.
6. For the denial path, block microphone access for localhost in browser site settings, reload, and confirm text mode still works while recording remains unavailable. Restore permission afterward if you want voice access.

Do not send real customer data in this manual check. The maintainer deferred physical microphone testing for v2.1.0. The Phase 6 run verified the native Record control renders, but did not click Record or grant microphone permission; actual microphone capture and permission-denied display remain a user-side acceptance check.

### Phase 5 evaluation and limits

`tests/fixtures/copilot_phase5_heldout_eval.json` audits less common phrasing and mixed requests before voice integration. `tests/fixtures/copilot_voice_eval.json` contains 40 mocked transcript scenarios, including metric/product names, mixed business and documentation queries, chained follow-ups, privacy requests, unsupported asks and provider/tool routing boundaries. Mocked audio providers test WAV decoding/resampling, input limits, transcription, agent integration, TTS output and graceful errors. The UI was browser-checked for KPI answers, RAG source citations, mixed multi-tool tables/charts, editable transcript submission, contextual follow-up, and generated WAV play/replay. A microphone was not captured.

One local synthetic-speech latency sample after adding the vocabulary hint measured **583 ms** for TTS, **1,449 ms** for STT, and **4 ms** for a grounded tool answer on the MacBook Air M4. “RetailIQ reports revenue, MAE and RMSE” transcribed with the exact terms in this sample. This is a single synthetic-speech run, not a latency benchmark or real-microphone accuracy score. The final test run passed **131 tests with 18 warnings**; warnings are existing Starlette deprecation and scikit-learn MLP convergence warnings. Evaluation scores and release status are recorded in `docs/CHANGELOG.md`. The interface is turn-based; it does not implement streaming, interruption, voice activity detection or real-time latency guarantees. Current implementation targets macOS Apple Silicon; local TTS is unavailable elsewhere. Existing session data and dataset boundaries remain enforced by the text agent.
