# Rebuilds the official mobile submission (global EER 1.83): 2 models, ensemble calibrator, predictions.
# Usage: powershell -File reproduce/mobile.ps1 -KVC C:\path\to\KVC_data [-Out runs\repro_mobile]
# About 9 GPU-hours on an RTX 4050 laptop GPU.
param([Parameter(Mandatory)][string]$KVC, [string]$Out = "runs\repro_mobile")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
function Invoke-Step($cmd) { Write-Host ">> $cmd"; Invoke-Expression $cmd; if ($LASTEXITCODE) { throw "failed: $cmd" } }

if (-not (Test-Path data\processed\kvc_mobile\meta.json)) {
  Invoke-Step "python scripts/prepare_kvc.py --dev $KVC/mobile/mobile_dev_set.npy --device mobile --out data/processed/kvc_mobile" }
if (-not (Test-Path runs\kvc_mobile_fewshot\best.pt)) { Invoke-Step "python scripts/train.py --config configs/kvc_mobile_fewshot.yaml" }
if (-not (Test-Path runs\kvc_mobile_supcon\best.pt)) { Invoke-Step "python scripts/train.py --config configs/kvc_mobile_supcon.yaml" }
if (-not (Test-Path runs\kvc_final_mobile_ens60k\final.pt)) {
  Invoke-Step ("python scripts/kvc_final.py fit --runs runs/kvc_mobile_fewshot,runs/kvc_mobile_supcon " +
    "--weights 0.7:0.3,0.5:0.5,0.3:0.7 --out runs/kvc_final_mobile_ens60k") }
New-Item -ItemType Directory -Force $Out\submission | Out-Null
Invoke-Step ("python scripts/kvc_final.py predict --dir runs/kvc_final_mobile_ens60k " +
  "--sessions $KVC/mobile/mobile_test_sessions.npy --comparisons $KVC/mobile/mobile_comparisons.txt " +
  "--out $Out/submission/mobile_predictions.txt")
Copy-Item $Out\submission\mobile_predictions.txt $Out\submission\mobile_unconstrained_predictions.txt
Write-Host "done: $Out\submission"
