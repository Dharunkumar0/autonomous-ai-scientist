# Autonomous AI Scientist — Research Workbench (v2)

A free, local, bounded research assistant for **tabular classification and regression**.
The original prototype remains intact. This is a functional research workbench, not an
unrestricted general-purpose AI scientist or a promise of perfect accuracy.

## Launch

From this project folder on the Windows laptop:

```powershell
py -3.12 -m streamlit run scientist_app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true --browser.gatherUsageStats false
```

Open http://127.0.0.1:8502 on this laptop. Choose a catalog dataset or upload a
labelled CSV; enter a goal, confirm dataset rights and appropriate independence or explicitly choose an entity ID column,
and run. An optional external test is evaluated only after model selection.
The original dashboard remains available through `dashboard.py`.

## Architecture

- **Data agent:** chooses from a deliberately small, rights-checked UCI dataset
  registry based on goal keywords; requires an explicit selection if ambiguous.
  Downloads only allowlisted HTTPS UCI archives; validates archive member and size
  and reads the required member in memory. No arbitrary web scraping.
- **Planning agent:** local Qwen2.5-1.5B-Instruct generates a constrained JSON plan
  (metric, family preference, two-round budget); schema and Python validation
  prevent unapproved operations. Invalid or unavailable LLM responses are explicitly
  marked as deterministic fallbacks.
- **Training agent:** handles mixed categorical/numeric CSVs, missing feature
  values, fold-local preprocessing, grouped splits for duplicate feature rows,
  dummy/linear/random forest/ExtraTrees comparison and two adaptive variants of the stronger
  non-dummy family. Three CV folds, at most 18 CV fits + one final fit. Five-minute CV search budget checked between candidates (not a hard per-fit timeout).
  The chosen model is frozen before holdout evaluation.
- **Review agent:** deterministic leakage and quality checks plus a constrained
  local-LLM advisory action. Holdout results do not trigger automatic retraining.
- **Orchestrator:** executes the phases in a bounded order, reports progress and
  stops on invalid input. LLM outputs are never executed as code, shell commands
  or arbitrary URLs.
- **Export/prediction:** unique staged run directories with a trusted local joblib model,
  JSON and Markdown reports, model/report integrity manifest, code and dataset hashes,
  provenance, CV scores, diagnostics, CSV prediction and a persistent history with
  explicit trusted-model reload.
- **Evaluation guard:** local SQLite registry fingerprints external feature populations
  before accessing results, detects reordered/relabelled reuse and requires explicit
  repeat authorization. First use means first known local use only, never proof of independence.

The original application and tests were not overwritten. The runtime and model
are stored separately in `D:\AI-Scientist-Runtime`; the app starts an authenticated
loopback-only llama.cpp server when requested and terminates its own process at
the end. No server is exposed to the network. GPU inference uses Vulkan on the
RTX 2050; model training uses CPU.

## Input and evaluation limits

8 MB maximum CSV and prediction file; 10,000 rows; 64 features; 50 labelled
rows minimum. Classification has 2–20 classes, at least ten rows per class,
and class-complete folds. Choose the target and task for uploaded datasets.
Select an optional entity ID column for repeated observations of the same entity;
that ID is excluded from model training, and connected duplicate/identity groups
are kept together in splits. The default assumes independent rows except exact/canonical
duplicate features. Numeric and categorical transformations are learned inside each training fold.
Target duplicates and overlapping external feature rows are rejected. Missing
targets, duplicate/blank headers, malformed records, NUL, oversized files and
unsupported classes fail closed. Undeclared group/time dependence, semantic near-duplicates,
domain-specific data leakage, bias and representativeness still require a human
domain review. Id columns are flagged rather than silently dropped.

No unrestricted discovery, literature-review engine, images, deep learning
training, code generation/execution, causal inference or automated publication.
No guaranteed score. Internal holdouts reused in development are not independent
final validation. Even an external test is only independent when genuinely
untouched. Domain shift may reduce performance substantially. Do not use results
for financial, medical or other consequential decisions without domain validation.

## Command-line runs

```powershell
py -3.12 scientist_agent.py --goal "Classify car acceptability" --dataset auto
py -3.12 scientist_agent.py --goal "Classify this table" --csv iris_sample.csv --target target --task classification
py -3.12 scientist_agent.py --goal "Predict wine quality" --dataset wine_quality --no-llm
py -3.12 benchmark_wine_external.py
```

Use an untouched labelled external CSV with `--external path.csv`. Optionally set
`--group-column entity_id` for uploaded data. The publisher-separated Digits test is
used automatically. For intentional reproducibility only, use `--allow-external-reuse`.
Models are
joblib/pickle-based and may execute code on unpickling: load only artifacts
generated in this trusted local workspace. Predictions via the dashboard do not
load any user-supplied model files.

## License and reproducibility

Runtime: official llama.cpp portable Windows Vulkan b6327 release (MIT),
archive SHA-256 `8b18051078292f7cda220652a9e793505b0cbd8c1c6a17e4cfb97fb25810ae08`.
Model: [Qwen2.5-1.5B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
Apache-2.0, Q4_K_M, commit `91cad51170dc346986eccefdc2dd33a9da36ead9`,
SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
[Official llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b6327).
Both downloads were hash-verified. No paid API, cloud GPU, new subscription or
paid model was used. Existing electricity and internet costs are excluded.
Pinned direct dependencies are listed in `requirements-v2.txt`.

Catalog datasets: [Car Evaluation](https://doi.org/10.24432/C5JP48) (Bohanec,
1988), [Banknote Authentication](https://doi.org/10.24432/C55P57) (UCI, 2012),
[Wine Quality](https://doi.org/10.24432/C56S3T) (Cortez et al., 2009),
[Abalone](https://doi.org/10.24432/C55C7W) (Nash et al., 1994), and
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
(Alpaydin & Kaynak, 1998), UCI
Machine Learning Repository, CC BY 4.0. Data changes: normalize delimiters,
headers and encoding; external wine benchmark excludes feature overlaps.
Original authors, source, dataset hashes and evaluation protocol are recorded
in run reports. User-uploaded data require the user's own rights.

## Tests

```powershell
py -3.12 -m unittest -v test_workflow test_tabular_experiment test_adaptive_search test_csv_dashboard test_scientist test_scientist_registry test_scientist_app
```

The offline tests cover original behavior, failure cases, grouped splitting,
candidate bounds, schema validation, safe catalog downloads, regression,
external overlap, export and model reload, prediction schema, and dashboard
entrypoint/stale-result clearing. Real GPU model and real UCI experiments are
separate integration checks. See the recorded historical results in VALIDATION.md; new runs create their own local artifacts in research_runs.

## Future work

Unseen domain-specific benchmark suites, time-aware experimental designs with explicit timestamps and embargoes, deeper model search or specialized models,
calibration, nested cross-validation, explainability/fairness audits, a broader
licensed catalog, dependency-lock and CI, security review, research literature
retrieval and stronger LLM planning. These are not claimed as completed.
