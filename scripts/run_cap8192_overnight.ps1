# Resumable overnight runner for the full 8,192-token cap counterfactual (Reviewer 2 #2).
# Prerequisites: Ollama server running on 127.0.0.1:11434, laptop on AC power, GPU idle.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\run_cap8192_overnight.ps1

$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Py = ".\.venv\Scripts\python.exe"
$Log = "results\logs\cap8192_overnight.log"

Write-Host "[1/6] Ensuring cap_reruns_full.csv exists..."
& $Py scripts\select_cap_reruns.py results\processed\grades_labelling.csv results\processed\cap_reruns_full.csv --per-cell 1000 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "select_cap_reruns failed with exit code $LASTEXITCODE" }

Write-Host "[2/6] Running stage cap_full (0.6b, 1.7b, 4b)..."
& $Py scripts\run_labelling.py --stage cap_full 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "cap_full failed with exit code $LASTEXITCODE" }

Write-Host "[3/6] Running stage cap_8b_full (8b, num_ctx=9216)..."
& $Py scripts\run_labelling.py --stage cap_8b_full 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "cap_8b_full failed with exit code $LASTEXITCODE" }

Write-Host "[4/6] Re-grading generations (gradable families)..."
& $Py scripts\grade_labelling.py results\raw\labelling results\processed\grades_labelling.csv --skip-open 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "grade_labelling failed with exit code $LASTEXITCODE" }

Write-Host "[5/6] Re-attributing energy and re-applying mains-power reruns..."
& $Py scripts\attribute_energy.py results\raw\labelling results\processed\energy_labelling_raw.csv 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "attribute_energy failed with exit code $LASTEXITCODE" }
& $Py scripts\apply_energy_reruns.py results\processed\energy_labelling_raw.csv results\processed\energy_rerun.csv results\processed\energy_labelling.csv 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "apply_energy_reruns failed with exit code $LASTEXITCODE" }

Write-Host "[6/6] Running analyze_cap8192_full.py..."
& $Py scripts\analyze_cap8192_full.py 2>&1 | Tee-Object -FilePath $Log -Append
if ($LASTEXITCODE -ne 0) { throw "analyze_cap8192_full failed with exit code $LASTEXITCODE" }

Write-Host "Overnight 8,192-token cap counterfactual complete."
