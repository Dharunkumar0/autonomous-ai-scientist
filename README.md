# Autonomous AI Scientist

A local, agent-assisted machine learning research workbench that converts a research goal and labelled tabular data into a tested model, research report, and reproducible Python recipe.

**Portfolio project by Dharun Kumar.** Developed with AI-assisted engineering and tested on a local Windows laptop. This repository contains the advanced v3.1 research lab, earlier workbench, automated tests, public sample data and reproducibility guides.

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

**87 automated tests passed** after adding goal/dataset alignment checks and configurable runtime setup. The results describe the tested data and protocols, not guaranteed real-world performance or state-of-the-art claims.

## Quick start (Windows, Python 3.12)

Clone the repository and install the tested direct dependencies in a virtual environment:

    git clone https://github.com/Dharunkumar0/autonomous-ai-scientist.git
    cd autonomous-ai-scientist
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
    .\.venv\Scripts\python.exe -m streamlit run scientist_lab_app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --browser.gatherUsageStats false

Open http://127.0.0.1:8503 on the same computer. Choose a research goal and matching public dataset or upload a rights-cleared labelled CSV. Confirm the data and public search inputs, then start the experiment.

The dashboard can run without a local Qwen checkpoint by using an explicitly labelled deterministic fallback. If the local model is not installed, turn off the Qwen option. See [SETUP.md](SETUP.md) for the optional local Qwen runtime, pinned downloads and benchmark commands. Dependency versions were tested on the original development machine; a fresh installation is not yet independently verified.


## Automated tests

After installing the dependencies, run the offline test suite from the repository root:

    .\.venv\Scripts\python.exe -B -m unittest discover -v

All 87 tests passed on the development laptop. The tests cover preprocessing and leakage controls, dataset discovery validation, bounded agent plans, model export and external evaluation reuse, generated recipe refit, and Streamlit dashboard interactions. The suite does not require any prior generated reports. The two included public data fixtures are documented in [DATASETS.md](DATASETS.md).


## Technologies

Python 3.12, scikit-learn, pandas, NumPy, Streamlit, locally hosted Qwen and llama.cpp. No new paid service or GPU rental was used. The local Qwen runtime is optional and does not use paid APIs.

## Documentation and benchmark scripts

- [SETUP.md](SETUP.md): installation, optional local AI runtime, checksums and CLI examples.
- [ADVANCED_RESEARCH_LAB.md](ADVANCED_RESEARCH_LAB.md): advanced architecture and workflow.
- [CROSS_DOMAIN_VALIDATION.md](CROSS_DOMAIN_VALIDATION.md): varied experiments, errors, metrics and limitations.
- [RESEARCH_WORKBENCH.md](RESEARCH_WORKBENCH.md): earlier v2 workbench.
- [VALIDATION.md](VALIDATION.md): historical v2 validation details.
- [DATASETS.md](DATASETS.md): public fixture attribution.
- [PROTOTYPE_GUIDE.md](PROTOTYPE_GUIDE.md): historical initial prototype instructions.
- [COSTS.md](COSTS.md): initial free-resource cost notes.

Benchmark scripts are included for reproducibility. Historical generated run artifacts are not distributed; run the scripts to generate your own local results.

## Project scope and data handling

Local model checkpoints, generated model artifacts, private run histories, credentials and unnecessary files stay off GitHub. Public dataset and language-model licenses remain subject to their respective upstream terms.

## Credits

- Qwen model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF (Apache 2.0)
- llama.cpp: https://github.com/ggml-org/llama.cpp
- UCI data: https://archive.ics.uci.edu/
- Crossref REST API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/

This project is an educational and research engineering portfolio demonstration. Model results should be reviewed in context before real-world use.
