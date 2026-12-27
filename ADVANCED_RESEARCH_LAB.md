# Autonomous AI Scientist — Advanced Research Lab (v3.1)

## Start here

Open http://127.0.0.1:8503 on this laptop. If it is not running, open the project folder in VS Code and run:

    py -3.12 -m streamlit run scientist_lab_app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --browser.gatherUsageStats false

Or run launch_advanced_scientist.ps1. The earlier research workbench remains available at port 8502; its original source and reports are preserved.

### End-to-end demonstration

1. Leave the default public query "ionosphere" and select classification. Enter a research goal.
2. Confirm that the separate public search keywords contain no confidential data and that the dataset is appropriate to use.
3. Click Discover datasets, then explicitly select a matching UCI dataset (a single result is preselected). Known topic conflicts between your goal, data and paper search are rejected; unknown cases require domain verification.
4. Choose a public scholarly search query, or disable literature search. Click Run advanced research. Local Qwen plans a metric and proposes experiments after inspecting the training CV results.
5. Review the hypothesis ledger, baseline comparison, frozen selected model, held-out metrics, citations, provenance, reviewer advice and actual stop condition.
6. Download the model, JSON/Markdown report and generated Python experiment recipe. Advanced run history preserves earlier runs. Models are loaded only after explicit trust and integrity checks.

Using a local CSV instead: select Upload CSV, choose classification or regression and target column; optionally specify a dependent entity identifier and an untouched external CSV. The goal, CSV contents, model inference and results stay local. Only the explicitly entered public keywords go to UCI/Crossref; public dataset downloads are from UCI. No paid model, GPU or API service.

## Architecture

- Orchestrator: scientist_lab.py coordinates retrieval, planning, experimentation, review and exports.
- Research and data discovery: scientist_research.py queries Crossref scholarly metadata and UCI dataset search/metadata. It validates public HTTPS host/paths, response sizes, DOI, publisher CSV metadata, schema and explicit CC BY 4.0 repository license link. Standardized tabular CSVs only; ambiguous matching, incompatible schema, potentially sensitive data identified in publisher metadata, and declared publisher-specific split recommendations fail closed.
- Planner and reviewer: existing local Qwen2.5-1.5B-Instruct GGUF through short-lived authenticated loopback llama.cpp. Deterministic fallback is explicitly identified if local AI is unavailable or output fails schema validation. Hypotheses are structured, never raw Python.
- Research evidence: up to six journal/conference records via Crossref; abstracts are considered locally when deposited, not republished in reports. Method tags identify explicit abstract keywords, not proof of a paper's findings, relevance, peer review or novelty. The planner can reference a valid record only; a selected source must mention the proposed method family in its abstract. Read originals for any scientific claim.
- Hypothesis/experiment engineer: compare dummy, linear, random forest and ExtraTrees, then propose at most three further CV experiments, such as kernel models, nearest neighbors, tuning variants and bounded second-order feature interactions composed with a linear estimator. The first exploratory round tries a different family. Polynomial composition is limited to 16 encoded numeric features and degree 2; unsuitable inputs never receive the candidate. AI-proposed candidate names are validated against the permitted set. The pipeline is compiled from trusted components. No untrusted AI text is executed.
- Train-only evaluation: group-aware three-fold CV, fold-specific preprocessing, explicit entity and exact-duplicate guards, separate external-set reservation, selection frozen before scoring the holdout. The loop stops after two successive proposals without a meaningful CV gain, a maximum of three rounds, or a time budget between fits. The 5-minute search time is checked between candidates, not a hard subprocess deadline. Final reviewer advice is not allowed to alter selection using holdout results.
- Reproducibility: report/model/recipe SHA-256 manifest, source signatures, local runtime versions, data hashes and unique atomic run directories. Transient OneDrive rename locks retry without overwriting any existing run. Artifact hashes prove integrity, not authenticity. Joblib is pickle-based; only trust locally generated files.
- v3.1 generated experiment.py refits the frozen selected algorithm on the exact original development CSV, with the recorded internal train partition or all development rows for external evaluation. It never scores holdout. Optional --full-development fits a deployment model instead. To run it, place the downloaded recipe in the project or add the project directory to PYTHONPATH. Pass the exact saved development CSV and a new output filename. Older v3.0 recipes explicitly fit all development rows. Public datasets can be retrieved via the logged source; if data changes, the recipe refuses a hash mismatch.

## Verified evidence (December 27, 2026)

| Run | Protocol | Result |
| --- | --- | --- |
| 94d0d687a6994a9a9bf5610fe53f9c86 | Live UCI Ionosphere discovery, Crossref 6 records / 2 abstracts; v3.0 internal development holdout | Accuracy 91.55%, macro F1 90.12%; adaptive trials did not beat initial ExtraTrees CV. |
| d951b16f7d724a01ba9700779b3157a3 | Fresh publisher-split UCI Pendigits, 7,494 development rows from 30 writers, 3,498 external rows from 14 different writers; exact feature overlap zero; v3.0 | Accuracy 97.31%, macro F1 97.34%; baseline ExtraTrees retained; no added CV improvement. |
| 74e04e7e926c4982b5991abfc8aa988a | v3.1 synthetic quadratic regression; 400 development rows from seed 69123 and 160 fresh synthetic test rows from seed 18388; not real-world validation | AI-proposed polynomial-linear pipeline selected; MAE 0.13960, RMSE 0.17630, R2 0.99986; training CV MAE gain 0.67371 vs initial ExtraTrees. |

The v3.1 final model's source hashes, recipe, reports and model all verified. Refitting the generated recipe produced matching predictions on five new input rows; the saved model loaded and emitted CSV predictions. The real advanced run-history dashboard rendered successfully. An earlier synthetic external attempt (seed 18387) finished evaluation but was not exported because of a Windows file-lock error; no result is reported, and the set was left reserved rather than reused. A new synthetic test population was generated after a bounded export-retry fix. No model or hyperparameter was chosen based on earlier held-out scores.

The Pendigits publisher record identifies the writer-independent split: https://doi.org/10.24432/C5MG6K. Ionosphere source: UCI repository, as recorded in the run provenance. Crossref official REST documentation: https://www.crossref.org/documentation/retrieve-metadata/rest-api/. UCI official Python access implementation: https://github.com/uci-ml-repo/ucimlrepo/blob/main/src/ucimlrepo/fetch.py. Public metadata can change; all run artifacts preserve the provenance observed at run time.

## Boundaries and next research milestone

This release is a functional advanced bounded tabular-ML research system, not an unrestricted general scientist. It does not browse arbitrary webpages, perform full-text systematic reviews, retrieve arbitrary private datasets, train image/language models, invent unrestricted new algorithms, execute arbitrary generated code, conduct real laboratory experiments, or prove original scientific discoveries. Publication-quality claims require independent external data, domain expertise, a pre-registered protocol and broader comparisons. Exact duplicates and declared entities are controlled; hidden groups, time dependence, semantic leakage, domain shift, licensing upstream and personal data require manual expert review. The public repository's license label is not a guarantee that every source is rights-cleared.

Accuracy and improvement are not guaranteed. Real classification results are not claimed as state of the art, and synthetic performance does not demonstrate real-world efficacy. The previous workbench and advanced lab share one external evaluation registry to avoid accidental test reuse. All local open-source runtime/model dependencies were already present; no paid service, rental or new subscription was used.


Final regression suite: 85 automated tests passed, including the original prototypes, safe retrieval, hypothesis rejection, bounded polynomial feature composition, external evaluation registry, atomic export retry, recipe refit and Streamlit entrypoints.


