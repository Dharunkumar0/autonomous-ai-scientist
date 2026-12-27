## Historical initial prototype guide

This guide preserves the original development stages. Local JSON outputs mentioned below are generated artifacts and are not committed. See SETUP.md for the current release.

## Advanced Research Lab (v3.1)

A separately tested advanced research dashboard is available on http://127.0.0.1:8503. See ADVANCED_RESEARCH_LAB.md for the research agents, source-grounded dataset discovery, safe hypothesis experimentation, validation results, quickstart and limitations. The earlier workbench remains unchanged.


# Autonomous AI Scientist

A local, bounded first milestone for reproducible machine-learning experiments.

## First milestone
A bounded classifier comparison on the built-in Iris dataset will select a candidate by training-set cross-validation and evaluate it once on a held-out test set.

This is a baseline pipeline, not yet a general-purpose scientist or an LLM agent. Accuracy is not guaranteed.

## Next steps
The prototype also supports bounded numeric CSV classification and a fixed two-round search (below). Next: validate on broader, independent datasets and develop and test planning and review stages.

## Run
`requirements.txt` records direct versions tested on this laptop. Transitive dependencies are not locked, and a fresh installation has not been tested.

From this project folder in PowerShell, with Python 3.12 and scikit-learn installed:
`py -3.12 baseline.py`
The script prints and overwrites `results.json` in the working directory.

## Baseline result
With seed 42 and scikit-learn 1.8.0, mean 5-fold training CV accuracy was: dummy 0.3333, logistic 0.9583, forest 0.9500.
Scaled logistic regression was selected. Held-out accuracy and macro F1 were 0.9333 (28 of 30 correct).
A second run on this laptop produced identical JSON. This small benchmark does not establish general performance.
## Local dashboard
Python 3.12 with scikit-learn, pandas and Streamlit is required. Tested here with Streamlit 1.53.1.

From this folder in PowerShell, run:

`py -3.12 -m streamlit run dashboard.py --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false`

Open the URL printed in the terminal (normally http://127.0.0.1:8501). Press Ctrl+C in the terminal to stop the server.
The Run Iris baseline button reruns the fixed experiment and overwrites `results.json`. The dashboard shows cross-validation scores, held-out metrics and the confusion matrix. It uses no paid API or cloud service.

## Validated review
Run `py -3.12 workflow.py` to rerun the fixed baseline, validate the saved metrics, and write `review.md`.
This overwrites `results.json` and `review.md`. It does not select data or plan experiments autonomously.

Run `py -3.12 -m unittest -v test_workflow` to check report rendering and selected validation failures.
## Local numeric CSV experiment (experimental)

Use a labelled CSV that you have permission to use. Each row should be an independent observation.
Choose the target column explicitly; all other columns must be numeric features.
Both CSV modes require unique column names. The loader rejects NUL bytes in headers, features and target labels before pandas can silently truncate a field. This includes quoted and multiline fields. The loader skips leading blank lines, accepts a UTF-8 BOM and interprets CSV quoting before checking for duplicates.
For example, `x,target,"target"` is rejected because automatic renaming could leave a copy of the target in the training features.

Every data record must have exactly as many fields as the header. Both modes reject extra or missing fields before pandas can infer an index or fill a short row. For a missing numeric feature, keep its empty cell (for example, `1,,a` under `x,y,target`). Blank lines between records are ignored. Quoted commas and newlines stay inside their field, so a multiline record counts as one row toward the 2,000-row limit.

In the project folder, replace the example path and target:
`py -3.12 tabular_experiment.py "path\to\data.csv" --target label --output my_results.json`

The JSON output is local. Existing output files are refused unless `--overwrite` is supplied.
The input CSV cannot be used as the output path, even with `--overwrite`.

Limits: at most 5 MB, 2,000 rows and 1–20 feature columns.
The label must have 2–20 classes, at least 10 rows each and no missing labels.
Missing numeric values are median-imputed within each training fold; entirely missing or infinite columns are rejected.
The seeded stratified 80/20 split reserves a test set. Five-fold training-only accuracy selects among
a most-frequent dummy classifier, scaled logistic regression and random forest.
The selected model is fitted on the training split and evaluated once on the held-out split.
JSON records CV accuracy, held-out accuracy and macro F1, not a saved model.

This split assumes independent rows. It does not detect leakage, repeated subjects, time ordering or biased labels.

## CSV in the dashboard

Start the local dashboard as above. Upload a labelled numeric CSV, enter the exact target column name, choose a mode and click **Run CSV experiment**.
For a demo, choose `iris_sample.csv` and target `target`. The sample is exported from scikit-learn's bundled Iris dataset.

- **Baseline** (default) runs `tabular_experiment.py` and shows mean training CV accuracy for the three original candidates.
- **Adaptive search (two rounds)** runs `adaptive_search.py` and shows separate tables for the initial comparison and the two refinements. Expand **Training accuracy by fold** to see all five scores per candidate.

Both modes display mean training CV accuracy to four decimal places. The JSON download retains the original precision.

Both modes show the selected model, held-out accuracy and held-out macro F1. They reuse the same seeded split for the same data. Comparing runs or choosing a mode based on those held-out scores is not independent final validation. Reserve fresh, untouched data for that purpose.

Each run uses a local subprocess with a 120-second timeout. The temporary CSV and JSON files are cleaned up afterwards.
Changing the upload, target or mode clears the previous result and both downloads. No model is saved.

Use **Download Markdown report** to save `csv_report.md` from the current result without rerunning training. It includes the uploaded basename and SHA-256, target, mode, seed, split sizes, mean training CV accuracy by round, selected model, held-out metrics and evaluation caveats. Missing metadata is marked unavailable. The same result always produces the same report. Use **Download JSON** for the original values and any fold-level scores.
The dashboard enforces 5 MB even if the upload widget displays a larger generic limit.

The downloaded JSON records the uploaded basename and SHA-256 of its bytes.
New baseline and adaptive CSV results include a `runtime_versions` object with `python`, `numpy`, `pandas` and `scikit-learn`. The experiment process records the versions it actually used, including when launched from the dashboard. This field contains no timestamps, paths, machine names or user identifiers.

The Markdown report shows the saved versions in a **Runtime versions** section. Older results without this field omit the section. The dashboard never substitutes versions from its own environment.

`dashboard_iris_results.json` is a verified demo download for `iris_sample.csv`.
`dashboard_iris_results_pre_fix.json` is an older artifact with a temporary filename; do not use it for provenance.

Run the dashboard, baseline and search tests with `py -3.12 -m unittest -v test_csv_dashboard test_tabular_experiment test_adaptive_search`.

## Bounded two-round search (CLI)

Run with a new output name:
`py -3.12 adaptive_search.py iris_sample.csv --target target --output my_adaptive_results.json`

This uses the same bounded numeric CSV validation as `tabular_experiment.py`. Choose a new output path. The search refuses to overwrite existing files, including the input CSV.

On the training split, it scores dummy, logistic regression and random forest by five-fold CV accuracy. It evaluates two fixed variants of the stronger non-dummy family on the same folds, then selects the highest CV mean among all five. Ties favor the earlier candidate.

Preprocessing is fitted within CV folds. The chosen model is fitted on the training split and evaluated once on the held-out split per run. The fixed budget is 25 CV fits plus one final fit; it does not guarantee improvement.

The Iris demo selected `logistic_high` (CV accuracy 0.9667; 30/30 held-out). This split was used in earlier development, so it is not an independent final test. Use untouched external data for a final assessment; repeated decisions based on test scores contaminate the holdout.

Selection optimizes accuracy, not macro F1. Random row splits can leak across groups or time; use an appropriate evaluation design for the dataset. CV selection itself can be optimistic.

Tests: `py -3.12 -m unittest -v test_adaptive_search` checks both refinement branches with mocked scores and rejects unknown candidates. The mock tests are not evidence of model quality.
