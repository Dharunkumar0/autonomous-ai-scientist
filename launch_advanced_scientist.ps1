$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
py -3.12 -m streamlit run scientist_lab_app.py --server.address 127.0.0.1 --server.port 8503 --server.headless true --browser.gatherUsageStats false

