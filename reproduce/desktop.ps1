# Rebuilds the official desktop submission (global EER 0.95): 3 models, ensemble calibrator, predictions.
# Usage: powershell -File reproduce/desktop.ps1 -KVC C:\path\to\KVC_data [-Out runs\repro_desktop]
# About 16 GPU-hours on an RTX 4050 laptop GPU; steps that already have their output are skipped.
param([Parameter(Mandatory)][string]$KVC, [string]$Out = "runs\repro_desktop")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
function Invoke-Step($cmd) { Write-Host ">> $cmd"; Invoke-Expression $cmd; if ($LASTEXITCODE) { throw "failed: $cmd" } }

if (-not (Test-Path data\processed\kvc_desktop\meta.json)) {
  Invoke-Step "python scripts/prepare_kvc.py --dev $KVC/desktop/desktop_dev_set.npy --device desktop --out data/processed/kvc_desktop" }
foreach ($c in "kvc_fewshot", "kvc_fewshot_w256", "kvc_fewshot_supcon") {
  $name = (Select-String -Path configs\$c.yaml -Pattern '^name:\s*(\S+)').Matches[0].Groups[1].Value
  if (-not (Test-Path runs\$name\best.pt)) { Invoke-Step "python scripts/train.py --config configs/$c.yaml" } }
Invoke-Step ("python scripts/kvc_final.py fit --runs runs/kvc_desktop_fewshot,runs/kvc_desktop_w256,runs/kvc_desktop_supcon " +
  "--weights 1:1:0,1:1:1,1:1:2,1:1:3,1:1:4,0:1:1,1:0:1,0:1:2,0:0:1 --out $Out")
Invoke-Step ("python scripts/kvc_final.py predict --dir $Out --sessions $KVC/desktop/desktop_test_sessions.npy " +
  "--comparisons $KVC/desktop/desktop_comparisons.txt --out $Out/submission/desktop_predictions.txt")
Copy-Item $Out\submission\desktop_predictions.txt $Out\submission\desktop_unconstrained_predictions.txt
Write-Host "done: $Out\submission (add the mobile files from reproduce/mobile.ps1, then zip the folder)"
