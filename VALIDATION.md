# Release verification — Autonomous AI Scientist Research Workbench

**Scope of this release:** locally executed, bounded tabular classification/regression
with licensed dataset discovery, a constrained local planning/review model, adaptive
model search, explicit entity grouping, an external-evaluation reuse guard, saved
research history, integrity-checked model export and prediction.

## Verified automated tests

**67 tests passed** in the full combined suite on the Windows laptop, Python 3.12.9,
scikit-learn 1.8.0, pandas 3.0.2, numpy 2.3.5, streamlit 1.53.1 and joblib 1.5.1.
This includes all 34 original prototype tests and 33 new tests. Local Qwen was
separately tested with the actual RTX 2050 Vulkan runtime; no mocked model inference
is counted as a live-model test.

## Recorded real experiments

| Dataset | Protocol | Accuracy / macro F1 or loss | Run ID |
|---|---|---|---|
| Car Evaluation | Internal development holdout | Accuracy 96.24%; macro F1 88.87% | 21cbba2e5e3241ca8fe707e515101445 |
| Banknote Authentication | Internal development holdout | Accuracy 100%; macro F1 100% | 948cca7e4a974f7f94dc03fe71c0688a |
| Red → white Wine Quality | External domain-shift test | MAE 0.6598 quality points; RMSE 0.8479; R² 0.0831 | b8ad5e49013a420886846963d48f7abc |
| Optical Recognition of Handwritten Digits | Publisher-separated test writers | Accuracy 96.88%; macro F1 96.88% | 9bcb641cd59c41be83df869ff4e139d6 |
| Abalone Ring Count | Internal development holdout | MAE 1.5273 rings; RMSE 2.1525; R² 0.5386 | d8a377b2bfa6484493229c3ba094ea90 |
| Iris (reused development dataset) | Final release smoke test, internal holdout | Accuracy 93.33%; macro F1 93.27% | 923e9619463c46d9817e67e3adeab700 |

Published Digits split: 3,823 development examples from 30 writers and 1,797
test examples from a different 13 writers, as documented by UCI. This is stronger
evidence than a random row-based internal holdout. The run selected ExtraTrees
with depth 14 using training CV, then evaluated the external test once. It was
recorded as first known local external evaluation. It is **not** a claim that
this model beats state of the art or generalizes to every handwriting domain.

The wine external test initially stopped safely because two feature-identical
rows appeared in both red and white datasets. Those two rows were excluded from
external evaluation using features only, before any scoring. The resulting 4,896
white wine test rows yielded MAE 0.6598 versus development CV MAE 0.4952; the
domain-shift degradation and low R² matter. Do not present this as perfect.
The first three historical runs predate expanded ExtraTrees search and the
new evaluation registry. Banknote planning used explicitly reported deterministic
fallback; later schema-constrained local model planning was verified. The later
Iris smoke run verifies the completed architecture and integrity manifest, not
independent model quality.

On the original development laptop, reports were saved in `research_runs/<run-id>/report.json`. Generated run artifacts are intentionally excluded from the public repository. Newer runs also have
`report.md`, `model.joblib` and an integrity `manifest.json`. Earlier runs
are retained without rewriting them. The benchmark results are observations on
these exact saved runs; further modifications require fresh validation.

## Acceptance checklist

- Real local Qwen model download and pinned release integrity verified.
- GPU detected, private authenticated loopback inference, temporary LLM process
  stopped after each run.
- User-uploaded labelled CSV and verified public catalog paths.
- Numeric and categorical preprocessing learned within training folds.
- Classification and regression; explicit entity IDs excluded from training.
- Training-only CV and bounded adaptive search; final held-out score computed
  after model selection; guarded external repeat attempts.
- Deterministic review checks plus local reviewer, with evidence guard against
  dismissing serious warnings.
- Saved model and exact-version metadata; trusted reload and prediction tests.
- Streamlit workbench, history, data, progress, diagnostics and downloads.
- Original prototype unmodified; no paid model/API/hosting/GPU rental.

## Limitations

This is a substantial, tested local **research workbench**, not unrestricted
scientific discovery. Five curated UCI datasets and user-supplied CSVs are
supported; no arbitrary web scraping, arbitrary code execution, raw-image or
text model training, causal claims, or automated deployment. Temporal validation
and domain-specific grouped/near-duplicate data beyond explicit entities require
additional design. All predictions have uncertainty; no 100% accuracy guarantee.
A SHA-256 integrity manifest is not a digital authenticity signature. Joblib
models must be trusted local artifacts. The local evaluation registry cannot
verify use outside the workspace or guarantee that a similar subset was never
evaluated. These limitations are intentional safety boundaries, not hidden gaps.

## Cost

No new paid services, no API charges and no external GPU rental. The existing
laptop, internet connection and electricity are used. The runtime/model were
downloaded from official sources and their hashes verified; see
`RESEARCH_WORKBENCH.md` for licensing and exact revision details.
