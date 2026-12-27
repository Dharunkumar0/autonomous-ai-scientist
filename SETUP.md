# Setup and reproducibility

## 1. Install and run the dashboard

Use Python 3.12 and Git. The Windows development environment used Python 3.12.9 and the direct dependency versions in requirements-v2.txt.

    git clone https://github.com/Dharunkumar0/autonomous-ai-scientist.git
    cd autonomous-ai-scientist
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
    .\.venv\Scripts\python.exe -m streamlit run scientist_lab_app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --browser.gatherUsageStats false

Open http://127.0.0.1:8503 in a browser on the same computer. You can run the bounded ML workflow without an LLM: turn off the local Qwen option in the sidebar. No paid service or access key is necessary.

The earlier dashboards are launchable via scientist_app.py (v2 workbench) and dashboard.py (historical prototype). Read the other guides for their different limits. The advanced workbench is the recommended entrypoint.

## 2. Optional local Qwen planning, hypothesis and review

The validated local inference configuration is Windows x64 + Vulkan GPU, llama.cpp b6327 and Qwen2.5-1.5B-Instruct Q4_K_M. The model is about 1.12 GB. GPU and driver compatibility varies. Without the matching runtime or if inference fails, the dashboard reports its deterministic fallback explicitly.

Install the [official llama.cpp b6327 release](https://github.com/ggml-org/llama.cpp/releases/tag/b6327) Windows Vulkan x64 archive, and the [official pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9). Keep them outside the repository. Verify the archive/model checksums before use.

A fresh runtime directory can be prepared in PowerShell as follows. If you already have a verified runtime, set AI_SCIENTIST_RUNTIME to that directory instead and do not repeat downloads.

    $env:AI_SCIENTIST_RUNTIME = Join-Path $env:USERPROFILE 'AI-Scientist-Runtime'
    $runtime = $env:AI_SCIENTIST_RUNTIME
    New-Item -ItemType Directory -Path $runtime -Force
    $zip = Join-Path $runtime 'llama-vulkan-b6327.zip'
    curl.exe -L --fail -o $zip 'https://github.com/ggml-org/llama.cpp/releases/download/b6327/llama-b6327-bin-win-vulkan-x64.zip'
    if ($LASTEXITCODE -ne 0) { throw 'Runtime download failed' }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower() -ne '8b18051078292f7cda220652a9e793505b0cbd8c1c6a17e4cfb97fb25810ae08') { throw 'Runtime checksum mismatch' }
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $runtime 'llama')
    $model = Join-Path $runtime 'qwen2.5-1.5b-instruct-q4_k_m.gguf'
    curl.exe -L --fail -o $model 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf'
    if ($LASTEXITCODE -ne 0) { throw 'Model download failed' }
    if ((Get-FileHash -LiteralPath $model -Algorithm SHA256).Hash.ToLower() -ne '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e') { throw 'Model checksum mismatch' }

The expected layout is:

    AI-Scientist-Runtime/
        llama/
            llama-server.exe
            (all DLLs and other files from the official archive)
        qwen2.5-1.5b-instruct-q4_k_m.gguf

Ensure the server executable is directly in the llama subdirectory. Run the dashboard from the same PowerShell session after setting AI_SCIENTIST_RUNTIME, and enable local Qwen in the sidebar. The application starts a short-lived authenticated server on localhost and checks the exact model's SHA-256. Its default path is D:\AI-Scientist-Runtime for compatibility with the original laptop. The environment variable supports a different disk or folder. A fresh environment or different GPU may need additional setup; the validated local configuration is not a guarantee for all systems.

Runtime license: MIT (llama.cpp). Model license: Apache 2.0 (Qwen checkpoint). No model weight is redistributed in this repository.

## 3. Execute a simple experiment from the CLI

    .\.venv\Scripts\python.exe scientist_lab.py --goal "Classify iris species" --csv iris_sample.csv --target target --task classification --no-llm

The included Iris fixture is a development dataset, not independent validation.

Try a public UCI dataset and optional scholarly literature:

    .\.venv\Scripts\python.exe scientist_lab.py --goal "Classify ionosphere measurements" --task classification --dataset-keywords ionosphere --paper-keywords "ionosphere signal classification machine learning" --no-llm

Public query strings are sent to UCI and Crossref. Use only nonconfidential search keywords. Dataset and literature APIs may change or be unavailable. Uploaded records and inference remain local.

## 4. Verify and reproduce

    .\.venv\Scripts\python.exe -B -m unittest discover -v

Unit and dashboard tests run with controlled inputs and do not need the GPU, external data services or a paid API.

Optional benchmark scripts: benchmark_lab_crossdomain.py (public discovery); benchmark_lab_pendigits.py (publisher writer-separated test split); benchmark_lab_synthetic.py (synthetic nonlinear regression); benchmark_wine_external.py (older v2 domain-shift study). These create new local reports and may need free public data downloads. They may run local Qwen if installed.

The external evaluation registry blocks re-evaluating an identical external feature population by default. Reusing a held-out set during development invalidates its independence; do not bypass the guard to claim better final performance.

The reports and generated Python recipes are saved under research_runs/ on the computer that runs the experiment. They are intentionally not committed here. Models use joblib, which is a pickle-based format: never deserialize untrusted model files.

See CROSS_DOMAIN_VALIDATION.md and ADVANCED_RESEARCH_LAB.md for recorded results, protocols and limitations. Historical report IDs in the documentation identify local recorded experiments, not files hosted in GitHub. Fresh results depend on the observed source data, package versions, hardware and local inference behavior.

