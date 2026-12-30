# AI Data Analyst Agent

A local Streamlit application for exploring CSV and Excel datasets through natural-language questions. It profiles and prepares tabular data, routes requests to deterministic Python analysis, displays charts, and exports PDF or DOCX reports.

**Project status:** a substantial local application with a broad passing regression suite. It is not certified or claimed to be production-ready. Provider quality, browser behavior after the latest source changes, and resource use at the configured upload limit still need further validation.

## Contents

- [What the application does](#what-the-application-does)
- [Development history](#development-history)
- [Architecture](#architecture)
- [Capabilities](#capabilities)
- [Installation and configuration](#installation-and-configuration)
- [Using the application](#using-the-application)
- [Testing and verified results](#testing-and-verified-results)
- [Performance measurements](#performance-measurements)
- [Current limitations](#current-limitations)
- [Roadmap](#roadmap)
- [Key modules](#key-modules)

## What the application does

The user uploads a dataset, receives a profile and data-quality summary, and asks questions in a Streamlit chat. Deterministic routing handles recognized analytical intents. For other supported requests, an LLM planner can return a structured tool decision. Python validates the request and computes analytical results from the active DataFrame.

The LLM does not execute Python or perform the application's tabular aggregations. Dataset-backed numerical answers come from Python tools. The model may still influence which tool is selected, and the quality of that selection depends on the provider and prompt; unsupported or ambiguous requests should be clarified instead of being presented as computed results.

The application supports CSV, XLSX, and XLS uploads. Excel loading reads the workbook's first worksheet. Chat state and active datasets are kept in Streamlit session memory; there is no database or durable chat store.

The goal is to make routine exploratory analysis accessible while keeping calculations reproducible and showing the limits of the available evidence.

## Screenshots

The repository includes UI screenshots under `docs/`:

<details>
<summary>View the current screenshot set</summary>

![Application interface](docs/1.png)
![Dataset overview](docs/2.png)
![Chat and dataset profile](docs/3.png)
![Report export](docs/4.png)
![Dataset profile card](docs/5.png)
![Chart example](docs/6.png)
![Question and answer](docs/7.png)

</details>

## Development history

The repository history includes implementation milestones **9d1c03f** (core and advanced analysis), **c4ed6c1** (intelligence delivery and charting), and **bbc882f** (reliability and edge-case hardening). The phase names below describe the project's development sequence, not separately released versions.

| Milestone | Implemented work verified in source | Evidence |
|---|---|---|
| Phase 1 — Core Intelligence | Canonical CSV/XLSX/XLS loading, profiling, quality evidence, deterministic data preparation, reversible preparation, undo, and upload lifecycle handling. | tools/dataset_loader.py, tools/data_profiling.py, tools/data_quality.py, tools/data_preparation.py, backend/preparation.py, and related tests |
| Phase 2 — Analytical Intelligence | Validated advanced analysis plans for distributions, missingness, outliers, relationships, comparisons, segmentation, rankings, trends, and time series; plus a separate constrained query engine. | tools/advanced_analysis.py, tools/query_engine.py, tools/analytical_contracts.py, tools/analytical_validation.py |
| Phase 3 — Intelligence Delivery | Natural-language routing, Streamlit chat, charts, PDF/DOCX generation, report evidence, bounded session history, and contract checks for runtime operations that map to the analytical contracts. | app.py, backend/agent.py, backend/reports.py, tools/planner.py, tools/chart_tools.py, tools/report_generator.py |
| Phase 3.5 — Edge-case hardening | Duplicate source-header rejection, safe bounded filenames, vectorized grouped queries, a 100-row presentation preview with full-result extrema, chart cleanup, packed missingness patterns, report error handling, and bounded session/history retention. | tools/dataset_loader.py, tools/query_engine.py, tools/chart_tools.py, tools/report_generator.py, backend/agent.py, and related regression tests |
| English Natural Language Audit | A deterministic corpus of 420 prompt templates: 42 request families × 10 wording styles, spanning 11 expected route labels. Deterministic route handling was improved for analytical intents, revenue contribution, unsupported causal requests, and chart disambiguation. | tools/english_question_corpus.py, tests/test_english_question_corpus.py, tools/planner.py, tools/analyst_insights.py |
| Estimated total revenue routing | A deterministic route handles eligible unfiltered total-revenue questions when no recorded revenue field is recognized but quantity and unit-price fields are. It multiplies those inputs and labels the result as estimated. | tools/analyst_insights.py, backend/agent.py, tests/test_estimated_total_revenue_routing.py |
| Release preparation | Runtime and development dependencies are separated, and generated reports, charts, local data, and local configuration are excluded from future source tracking. | requirements.txt, requirements-dev.txt, .gitignore |

### English corpus scope

The 420 entries are generated from reviewed templates; they are not 420 distinct live-model evaluations. Corpus integrity checks cover all cases, while the deterministic routing assertion currently targets five selected families (50 wording cases). The expected route labels are evaluation metadata, not a guarantee that every family is fully implemented in the live runtime.

### April sales estimated-revenue example

The local validation file data/Sales_April_2019.csv (not included in the repository because data/ is ignored) has no recorded Revenue column. It contains Quantity Ordered and Price Each, so eligible total-revenue questions can use:

~~~text
estimated line revenue = Quantity Ordered × Price Each
~~~

The canonical loader reports 18,383 source records, excluding 59 completely empty records and 35 exact repeated-header records. The resulting analysis frame contains 18,289 rows. The two calculation inputs have no missing or invalid numeric cells in that canonical frame, so all 18,289 rows contribute to the verified estimate of **3,396,059.11**. This is an estimate derived from quantity and unit price, not a recorded revenue measure. If either input is missing or invalid in another dataset, that row does not contribute to the estimated total.

The deterministic total route applies only when the request is recognized as an ungrouped, unfiltered total or overall sales/revenue question, no recognized revenue field exists, and both quantity and price roles are identified. Grouped, filtered, or time-scoped requests remain on the planner/query path.

## Architecture

~~~mermaid
flowchart TD
    U[User] --> UI[Streamlit UI - app.py]
    UI --> AG[Backend agent - backend/agent.py]
    AG --> ROUTE{Deterministic intent route?}
    ROUTE -->|Yes| DISPATCH[Validated tool dispatch]
    ROUTE -->|No| PLAN[Planner - tools/planner.py]
    PLAN --> LLM[FreeLLMAPI client - tools/llm_client.py]
    LLM --> PLAN
    PLAN --> DISPATCH
    DISPATCH --> QUERY[Query engine - tools/query_engine.py]
    DISPATCH --> ADV[Advanced analysis - tools/advanced_analysis.py]
    DISPATCH --> INS[Business and dataset insights - tools/analyst_insights.py]
    DISPATCH --> PROFILE[Profiling and quality tools]
    DISPATCH --> CHART[Chart generation - tools/chart_tools.py]
    QUERY --> RESULT[Python-computed result]
    ADV --> RESULT
    INS --> RESULT
    PROFILE --> RESULT
    RESULT --> HISTORY[Session state and bounded analysis history]
    CHART --> HISTORY
    HISTORY --> UI
    UI --> REPORT[Report service - backend/reports.py]
    REPORT --> EXPORT[PDF/DOCX generator - tools/report_generator.py]
~~~

### Request and result flow

1. app.py receives an upload or chat question and stores UI state in Streamlit session state.
2. backend.agent.load_dataset_into_chat() validates the actual upload byte count, creates a temporary upload directory, loads the canonical dataset, builds profile and quality evidence, and cleans up the temporary upload directory.
3. For a question, backend.agent.answer_question() enters _run_question(). Deterministic analytical intent handlers run before the general planner where implemented.
4. If deterministic routes do not resolve the request, tools.planner.plan_next_action() calls the FreeLLMAPI client and validates the returned {tool, arguments} shape.
5. The agent dispatches to Python query, advanced-analysis, insight, profile, chart, or chat functions. Query and advanced-analysis inputs are validated at their respective boundaries. AR-01 contracts are mapped and validated for supported overview/profile/query shapes; this contract adapter does not cover every legacy or specialized route.
6. Python computes supported analytical values. The agent formats the result, retains bounded context, and returns it to Streamlit. Reports are generated separately from stored profile, analysis, quality, preparation, and conversation evidence.

The planner prompt includes a dataset profile, category examples, the question, and bounded conversation context. The complete DataFrame is not sent as the query-engine input to the provider, but profile values and user text may be included in the LLM request. A local gateway address alone does not establish where that gateway routes requests; review the provider's own privacy and routing behavior before using sensitive data.

The planner contains an explain_result helper, but the current main agent path formats query and advanced-analysis results through Python formatters. Do not assume every answer receives an LLM-written explanation.

## Capabilities

### Ingestion, profiling, and quality

- Loads CSV, XLSX, and XLS files, with Excel data read from the first worksheet.
- Applies a configurable upload limit, defaulting to 200 MiB (DATASET_MAX_UPLOAD_MB). The backend checks the actual byte count before parsing.
- Rejects duplicate source column names and structurally malformed CSV records rather than allowing ambiguous or shifted columns.
- Excludes completely empty records and rows that exactly match every source header. It does not treat every partially missing row as structurally empty.
- Preserves source column labels. The canonical analysis frame converts recognized numeric and date columns; invalid typed values become missing in that frame and are counted separately in quality evidence. The parsed source DataFrame is retained as a source snapshot.
- Reports source/retained row counts, structural exclusions, per-column missing cells, invalid numeric/date cells, detected logical types, duplicates, distributions, and data-quality findings.

### Data preparation

The tools.data_preparation.apply_preparation() function supports explicit operations for:

- Dropping rows or columns based on missingness.
- Imputing by mean, median, mode, a supplied value, forward fill, or backward fill.
- Dropping duplicates and converting column types.
- Detecting or treating outliers.
- Normalizing strings, selecting or renaming columns, deriving columns, filtering rows, and sorting rows.

Preparation returns an audit record with before/after dimensions and affected row/cell counts. backend.preparation refreshes derived profile and quality state, retains a bounded history, supports up to three undo states, and can restore the canonical post-ingestion frame. Operations are deterministic Python transformations; the app does not ask the LLM to clean data automatically.

### Query and advanced analysis

The query engine (tools/query_engine.py) supports:

- Aggregations: sum, mean, median, min, max, count, distinct count, standard deviation, and percentage of matching rows. Percentage uses all rows that pass the query filters as its denominator, including rows missing the percentage column.
- Filters: equality/inequality, numeric comparisons, ranges, and missing/not-missing checks.
- Grouping, sorting, selected-row output, limits, and date grouping by day, month, or year.
- A 100-row formatted preview. Group calculations and highest/lowest statements use the complete result set, not only the preview.

The advanced engine (tools/advanced_analysis.py) validates typed plans and supports:

| Operation | Implemented behavior and caveats |
|---|---|
| Distribution | Numerical summaries and deterministic histograms; categorical/text frequencies; date ranges and timestamp counts. |
| Missing patterns | Per-column missing counts, complete rows, and co-missing row patterns. |
| Outliers | Numeric 1.5×IQR screening. The minimum sample is four; flagged observations are statistical outliers, not confirmed data errors. |
| Relationships | Pairwise complete-case Pearson, Spearman, and sample covariance for numeric pairs, with sample/exclusion evidence. |
| Comparison | Supported grouped metrics and descriptive comparisons; conclusions are bounded by the observed data and sample sizes. |
| Segmentation | Deterministic metrics by explicitly supplied grouping keys. Rows missing a grouping key are excluded and reported. |
| Ranking | Top/bottom N over supported grouped metrics; multiple metrics require an explicit rank metric. |
| Trend/time series | Explicit date column and day/week/month/year frequency; reports duplicate timestamps, interval irregularity, and missing periods where available. No forecasting is performed. |

Specialized deterministic insights also include product revenue ranking/contribution, total recorded or estimated revenue, product-price anomaly screening, and data-derived key findings. Price screening compares values within product groups and distinguishes statistical evidence from confirmed errors. It does not infer a product's business legitimacy beyond observed data.

### Natural-language interaction and provider

- Deterministic routes handle supported dataset-overview, relationship, business-insight, revenue, price-anomaly, and unsupported causal/forecasting intents where code provides a route.
- The planner uses FreeLLMAPI's OpenAI-compatible non-streaming Chat Completions endpoint when a request needs planner routing. Default configuration is http://127.0.0.1:31415/v1 with model auto; provider, base URL, and model are configurable.
- The client uses Bearer authentication, bounded retries for selected transient HTTP statuses, and sanitized error messages. It never silently falls back to Groq.
- The planner returns a structured tool decision; Python validation and execution remain responsible for supported calculations.
- Follow-up context is drawn from bounded prior query/analysis information. Compound requests requiring multiple sequential analytical steps are not generally orchestrated as a multi-step plan.

### Charts and reports

- Matplotlib chart types: bar, line, histogram, scatter, pie, and correlation heatmap. Rendering bounds bar categories to 12, pie categories to 8, line points to 60, and scatter points to 2,000.
- Chart selection uses explicit chart intent and data types. Numeric validation rejects missing/unusable requested inputs rather than silently substituting a misleading column. Rendering bounds category/point counts for readability.
- Chart output names are sanitized and length-bounded. Failed chart saves close the figure and remove partial output.
- PDF and DOCX reports share sections for executive summary, dataset overview, quality evidence, column details, preparation history, verified analytical results, and Q&A. Existing chart files in the conversation can be embedded in PDF output.
- PDF core Helvetica output replaces characters outside its supported encoding; this is not full Unicode or Arabic rendering. DOCX has broader text support.

### Errors and session lifecycle

- Planner response, contract validation, analytical input, provider, and unexpected runtime errors are classified separately at the public answer boundary.
- Upload temporary directories are cleaned after ingestion success or failure. User-owned input files are not removed.
- Chat and DataFrame state are held in memory for the Streamlit session. Query preview storage is bounded to 100 rows, analysis history to 20 entries, preparation history to 100 records, and undo state to three frames; there is no persistence database, multi-user account model, or durable job queue.

## Installation and configuration

### Prerequisites

- Python 3.12 or later (the pinned NumPy and SciPy versions require Python 3.12+).
- A separately running FreeLLMAPI-compatible gateway if natural-language planner calls are needed.
- Windows PowerShell examples are provided below; the app can run from another Python environment that satisfies the same dependencies.

The runtime and development dependencies are listed in requirements.txt and requirements-dev.txt. The pinned versions match the environment used for the latest full test run. From the project root in PowerShell:

~~~powershell
Set-Location "C:\path\to\AI_Data_Analyst"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
~~~

python-dotenv loads the local .env file. openpyxl supports XLSX, and xlrd supports legacy XLS files. scipy provides optional inferential statistics used by specialized insight analysis.

### Configure FreeLLMAPI

The repository does not start or install the FreeLLMAPI gateway. Start it separately using its own documented setup, then configure the application to reach its OpenAI-compatible API.

Create .env from the example only if the file does not already exist; this avoids overwriting local settings:

~~~powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
~~~

Use local values in .env:

~~~dotenv
LLM_PROVIDER=freellmapi
LLM_BASE_URL=http://127.0.0.1:31415/v1
LLM_MODEL=auto
FREELLMAPI_API_KEY=replace-with-your-local-key
DATASET_MAX_UPLOAD_MB=200
~~~

Replace the placeholder locally; never commit the real key. .env is listed in .gitignore. Environment variables take precedence over .env because the app loads dotenv with override=False. The API key is not written in .env.example.

To check TCP connectivity to the gateway from the same machine, use:

~~~powershell
Test-NetConnection 127.0.0.1 -Port 31415
~~~

This checks the port only. Planner requests also require valid gateway authentication. Do not paste the key into the command line or a support message. If the gateway runs in a container, VM, or another host, 127.0.0.1 may refer to the wrong network namespace; configure LLM_BASE_URL to the address reachable by the Python process.

### Start the application

~~~powershell
Set-Location "C:\path\to\AI_Data_Analyst"
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
~~~

Open [http://localhost:8501](http://localhost:8501). The app can load and profile a dataset without making an LLM request, but planner-dependent questions need the gateway and credential.

## Using the application

1. Upload a CSV, XLSX, or XLS file in the sidebar.
2. Review dimensions, logical column types, data-quality findings, and the generated dataset overview.
3. Use the preparation controls if you need explicit transformations. Preparation operations create audit records and support undo.
4. Ask a question about the data. Examples:

   - What does this data represent?
   - What are the key insights in this dataset?
   - What is the total revenue?
   - Compare revenue across regions.
   - What is the relationship between Price Each and Quantity Ordered?
   - Are there unusual product prices? Distinguish expensive products from potential errors.
   - Show monthly sales between 2025-01-01 and 2025-02-28.
   - Create a bar chart of Revenue by Region.

   Exact column availability matters. If the dataset lacks a requested metric or a filter cannot be interpreted safely, the application may clarify or return an unsupported-analysis response.
5. Select PDF or Word in the report controls and generate an export. Reports reflect the current session's stored analysis and conversation evidence.

For the April sales sample, the total-revenue question is explicitly labeled estimated because it uses quantity multiplied by unit price. A dataset with a real revenue field uses that field instead when its name is recognized.

## Testing and verified results

The latest verified local regression run was:

~~~text
python -m pytest -q
501 passed, 2 warnings
~~~

The run was performed with Python 3.14.6 in the current development environment.

The two warnings were dependency warnings, not test failures:

1. The installed AnyIO pytest plugin imports the deprecated pytest CallSpec2 alias; pytest warns that it is scheduled for removal in pytest 10.
2. The installed fitz package reports that its API is deprecated and recommends pymupdf.

Additional checks:

~~~text
python -m ruff check .   -> All checks passed
git diff --check         -> Passed (Git may print line-ending normalization notices on Windows)
~~~

Coverage includes ingestion quality and lifecycle, preparation/undo, advanced-analysis validation and calculations, query behavior, routing, chart inputs and failures, report export, runtime contracts, and Streamlit AppTest paths. AppTest is automated Streamlit testing; it is not a substitute for manually checking the running browser.

The April sales regression uses the optional local dataset and is skipped when that file is unavailable.

### Live provider evidence

One authenticated FreeLLMAPI Chat Completions request returned HTTP 200. One real answer_question() call also invoked the planner using a five-row synthetic dataset and returned grouped row counts matching the source records: North 2, South 2, East 1. This verifies one successful provider-to-agent path only. It is not a comprehensive live benchmark of all request families, provider failure modes, latency, or semantic accuracy.

The latest-code response has not yet been verified in the running Streamlit browser. A previously running process showed stale behavior after source changes; restart the app before manually checking the latest code.

## Performance measurements

These timings were measured on generated synthetic CSVs in temporary directories. They are observations for these runs, not service-level guarantees or before/after claims.

| Rows | CSV size | Load | Profile | Grouped query | Traced load peak |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.40 MB | 0.321 s | 0.101 s | 0.006 s | 3.1 MiB |
| 100,000 | 3.97 MB | 2.204 s | 0.129 s | 0.010 s | 31.9 MiB |
| 500,000 | 19.90 MB | 11.988 s | 0.403 s | 0.035 s | 154.9 MiB |

For the 10,000-row run, chart generation took 0.476 s, PDF export 0.008 s, and DOCX export 0.033 s. All generated chart/report artifacts were placed in a temporary directory and cleaned up.

The memory figures are tracemalloc-reported Python allocations, not total process RSS or native-library peak memory. Hardware/runtime details beyond the Python version were not recorded. The default 200 MiB upload limit has not been stress-tested at the boundary, and multi-gigabyte datasets have not been loaded in these benchmarks. Do not extrapolate these measurements to larger files or different machines.

## Current limitations

- The planner chooses one tool for a request. Sequential compound plans that require one analysis to feed another are not generally executed as a coordinated workflow.
- Arbitrary derived metrics are unsupported unless an existing deterministic insight explicitly implements them. The query engine does not act as a general expression evaluator.
- The English prompt corpus is template-based and deterministic route tests cover only selected families. Live planner routing and semantic accuracy have not been comprehensively measured.
- Only one real planner-to-agent request is documented above. Provider latency, rate limiting, long-running requests, and a broad set of server failures still need systematic evaluation.
- The latest source has passing AppTest coverage, but the current running browser process has not been restarted and manually verified against that source.
- The 200 MiB cap does not by itself guarantee safe memory use: ingestion retains a parsed source snapshot and a canonical analysis frame, and profiling/analysis allocate additional working memory.
- Session state is in memory and is not durable across a new Streamlit session or process restart.
- PDF Helvetica output is not full Unicode/Arabic rendering; unsupported characters are replaced.
- A local FreeLLMAPI gateway may route to a remote model provider. The app sends dataset profile information and conversation text for planner calls; review data-handling requirements before using sensitive data.

## Roadmap

Only unfinished work identified during the current audit is listed here.

### Immediate

1. Restart Streamlit so the running process imports the latest source.
2. Manually verify What is the total revenue? against the April dataset. Confirm the displayed total is 3,396,059.11, is marked as estimated, and describes the quantity-times-price formula and eligible row count.

### Short term

1. Measure full process RSS and peak memory, not only Python traced allocations.
2. Test realistic data near the configured 200 MiB upload cap and verify application stability, cleanup, and response time.
3. Expand larger-dataset benchmarks while recording hardware/runtime context and keeping generated artifacts isolated.

### Medium term

1. Evaluate planner routing against realistic questions and schemas, with independent result checks and recorded latency/failure outcomes.
2. Add deliberate compound-question orchestration only after specifying validation, intermediate evidence, and failure semantics.
3. Improve observability for provider availability and classified request failures without logging credentials or sensitive dataset values.

## Key modules

| Module | Responsibility |
|---|---|
| app.py | Streamlit UI, upload/report controls, chat rendering, and session-state integration. |
| backend/agent.py | Dataset-to-chat loading, deterministic and planner routing, tool dispatch, response formatting, and bounded result/history retention. |
| backend/session.py | In-memory chat creation, rename, deletion, reset, and message handling. |
| backend/preparation.py | Session-level preparation, derived-state refresh, history, undo, and canonical restore. |
| backend/reports.py | Chooses PDF or DOCX generation and passes session evidence. |
| tools/dataset_loader.py | Upload-size validation, CSV/XLSX/XLS parsing, canonical conversions, and ingestion-quality evidence. |
| tools/data_profiling.py, tools/data_quality.py | Structured profile summaries and quality findings. |
| tools/data_preparation.py | Pure DataFrame preparation operations and audit records. |
| tools/query_engine.py | Validated filters, selections, aggregations, grouping, sorting, and result formatting. |
| tools/advanced_analysis.py | Typed advanced plans and deterministic statistical, comparative, ranking, and time-series calculations. |
| tools/analyst_insights.py | Deterministic relationship, business, product-price, revenue, and dataset insight functions. |
| tools/planner.py, tools/llm_client.py | Intent routing, structured planner response parsing, and FreeLLMAPI HTTP client. |
| tools/analytical_contracts.py, tools/analytical_validation.py, tools/runtime_contract_mapping.py | Typed analytical contracts, validators, and supported legacy-runtime mappings. |
| tools/chart_tools.py | Chart type selection, input validation, rendering, and output cleanup. |
| tools/report_generator.py | Shared report section assembly and PDF/DOCX output. |
| tests/ | Deterministic regression tests, Streamlit AppTest coverage, analytical evaluation corpus tests, and mocked provider-client tests. |

## License

The project is licensed under the [MIT License](LICENSE).

