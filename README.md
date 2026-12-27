# Autonomous AI Scientist

A local, agent-assisted machine learning research workbench that converts a research goal and labelled tabular data into a tested model, research report, and reproducible Python recipe.

**Portfolio project by Dharun Kumar.** Developed with AI-assisted engineering and tested on a local Windows laptop. This repository is being published in stages. The core machine learning engine is now included; the agent orchestration, dashboard, tests, and full setup guide will follow as separate commits.

## What it does

The system retrieves public scholarly metadata and licensed datasets, validates inputs, proposes controlled experiments, compares machine learning models, and evaluates the selected model on separate data. The research workflow has a bounded Python orchestrator with a local language model for planning, hypothesis generation and review.

### Architecture

Research goal + dataset

1. **Research and dataset discovery:** Crossref scholarly metadata and the UCI Machine Learning Repository.
2. **Planning and hypothesis agents:** local Qwen2.5-1.5B-Instruct proposes experiment configurations using validated structured output.
3. **ML execution engine:** scikit-learn fits preprocessing inside training folds, compares models and tests candidate improvements.
4. **Evaluation and review:** the system freezes model selection before evaluating holdout data, records limitations and suggests next steps.
5. **Local dashboard:** Streamlit displays evidence, experiment history, reports, model downloads and a reproducible recipe.

The system never executes arbitrary model-generated Python. It supports bounded tabular classification and regression rather than unrestricted scientific discovery.

## Validation highlights

| Experiment | Protocol | Result |
| --- | --- | --- |
| Rice variety classification | Internal development holdout | 92.91% accuracy |
| Car acceptability | Internal development holdout | 95.38% accuracy |
| Pen-based handwritten digits | Publisher-defined writer-separated test, v3.0 | 97.31% accuracy |
| Synthetic nonlinear regression | Separate synthetic test, v3.1 | MAE 0.1396 |

**86 automated tests passed** after adding goal/dataset alignment checks. The results describe the tested data and protocols, not guaranteed real-world performance or state-of-the-art claims.

## Technologies

Python 3.12, scikit-learn, pandas, NumPy, Streamlit, locally hosted Qwen and llama.cpp. No new paid service or GPU rental was used. Source and setup details will be included in subsequent commits.

## Project scope and data handling

Local model checkpoints, generated model artifacts, private run histories, credentials and unnecessary files stay off GitHub. Public dataset and language-model licenses remain subject to their respective upstream terms.

## Credits

- Qwen model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF (Apache 2.0)
- llama.cpp: https://github.com/ggml-org/llama.cpp
- UCI data: https://archive.ics.uci.edu/
- Crossref REST API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/

This project is an educational and research engineering portfolio demonstration. Model results should be reviewed in context before real-world use.
