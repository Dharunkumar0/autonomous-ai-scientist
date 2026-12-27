# AI Scientist cross-domain verification — December 27, 2026

## Actual experiments on the laptop, no paid services

Each completed experiment retrieved public UCI data and Crossref records, used local Qwen to plan and propose bounded model experiments, selected using development-only CV, scored an internal holdout after freezing selection, and verified the saved model/report/recipe hashes. Internal holdout results are development estimates, not evidence of external real-world efficacy. Model metrics on different datasets are not comparable.

| Dataset and task | Chosen model | Held-out result | Rows (development fit / holdout) |
| --- | --- | --- | --- |
| Rice varieties, classification | Logistic Regression (linear) | 92.91% accuracy, 92.76% macro F1 | 3,048 / 762 |
| Concrete compressive strength, regression | ExtraTrees | MAE 3.1643; RMSE 5.1050; R2 0.9162 | 821 / 209 |
| Airfoil self-noise, regression | ExtraTrees | MAE 0.9982; RMSE 1.3807; R2 0.9626 | 1,202 / 301 |
| Real estate valuation, regression | Random Forest, depth 10 | MAE 4.4002; RMSE 5.8644; R2 0.7941 | 330 / 84 |
| Car acceptability, classification | ExtraTrees | 95.38% accuracy; 88.17% macro F1 | 1,382 / 346 |

Regression MAE and RMSE are errors in the target's units, not percentage accuracy. R2 measures explained variation in this evaluation. The car experiment reuses a development dataset and split previously used by the project, not an independent new external test.

## Findings

- ExtraTrees is not hard-coded. Rice selected a linear classifier, and real estate selected a tuned random forest. The real estate adaptive search lowered development CV RMSE from 7.99997 to 7.95444 (gain 0.04554). Rice, concrete and airfoil retained their initial best model; the two new hypotheses did not improve the training-CV metric. Car retained ExtraTrees. This is a valid honest result, not a failure to train. The small local Qwen chose repetitive candidates on these different datasets; broader adaptive search and evaluation are possible future improvements.
- Four compatible new UCI datasets completed. The chess dataset was safely blocked because the publisher-standardized CSV has a 36-column header but 37 values in all 3,196 records; UCI metadata also describes only 36 columns and labels wtoeg as the target. No safe automatic reconstruction follows from that metadata. No score was generated for chess.
- Intentional negative tests: ambiguous rice query without a selection, above-cap Dry Bean dataset, small minority class in Glass Identification, and incompatible regression task for rice were all rejected correctly. No score was made up.
- Genuine usability issue observed: a development usability check found that a car goal could be paired with the Banknote Authentication dataset; a high score on banknotes would not measure performance on cars. The earlier dashboard defaulted to the first catalog item. Now the dashboard preselects the known catalog match or asks for an explicit selection, requires discovery before public selection, shows the chosen target/task, and rejects obvious known topic mismatches before training. The engine also rejects obvious conflicts with selected public data or paper keywords. Unknown topics still require human verification; lexical guards do not establish semantic task correctness.
- A correctly matched car experiment was run after the guard patch. Its Crossref search returned six titles but no deposited abstracts, disclosed in the report. No paper findings are claimed.

## Evidence

- Rice: UCI dataset https://doi.org/10.24432/C5MW4Z ; run b7a9cfb57aaf496497f0089125203063.
- Concrete: UCI dataset https://doi.org/10.24432/C5PK67 ; run 6610c73bf86f4328bfe3f581da60b0d6.
- Airfoil: UCI dataset https://doi.org/10.24432/C5VW2C ; run 4bee3bfd505e4361b299439bea087920.
- Real estate: UCI dataset https://doi.org/10.24432/C5J30W ; run 1084f181c5e749abb4baebf98d0e18a4.
- Car: UCI dataset https://doi.org/10.24432/C5JP48 ; run e0fe8a41dac145f8b80b19032cc1dbf6.
- Reproduce the public benchmark with benchmark_lab_crossdomain.py; it writes a new local JSON summary. Raw historical run artifacts are not included.
- These results are available in the Advanced run history on http://127.0.0.1:8503. Prior runs have not been modified. No paid service was used.



After the goal/topic guard fix, all 86 automated tests passed (35.940 seconds), including actual dashboard selection and mismatched-goal rejection. The updated dashboard health endpoint returned ok.
