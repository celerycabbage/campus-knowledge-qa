$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot

$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $VenvPython)) {
    $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $PythonCommand) {
        throw 'Python was not found. Install Python 3.12 or activate a Python 3.12 Conda environment.'
    }

    try {
        $PythonVersion = & python -c 'import sys; print(sys.version_info[0], sys.version_info[1], sep=chr(46))'
        if ($LASTEXITCODE -ne 0) {
            throw 'Python version check failed.'
        }
    }
    catch {
        throw 'The python command could not be started. Install Python 3.12 or activate a Python 3.12 Conda environment.'
    }

    if ([string]::IsNullOrWhiteSpace($PythonVersion) -or $PythonVersion.Trim() -ne '3.12') {
        throw "Python 3.12 is required. Current version: $PythonVersion"
    }

    Write-Host 'Creating the project virtual environment...'
    & python -m venv .venv
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -e .
}

& $VenvPython -c 'import fastapi, numpy, prometheus_client, requests, sentence_transformers, uvicorn'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing missing or updated project dependencies...'
    & $VenvPython -m pip install -e .
    if ($LASTEXITCODE -ne 0) {
        throw 'Project dependency installation failed.'
    }
}

$env:PYTHONPATH = Join-Path $ProjectRoot 'src'
Write-Host 'Campus Knowledge QA: http://127.0.0.1:8000'
& $VenvPython -m uvicorn campus_knowledge_qa.api:app --host 127.0.0.1 --port 8000
