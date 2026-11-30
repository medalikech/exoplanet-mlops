param([Parameter(Mandatory = $true)][int]$Cycle)

(Get-Content params.yaml) | ForEach-Object {
    if ($_ -match '^\s+cycle:') { "  cycle: $Cycle" } else { $_ }
} | Set-Content params.yaml

if ($Cycle -eq 1) { dvc repro --force } else { dvc repro }
if ($LASTEXITCODE -ne 0) { Write-Error "dvc repro failed"; exit 1 }

Write-Host "`n--- drift.json ---"
Get-Content reports\drift.json
Write-Host "`n--- metrics.json ---"
Get-Content reports\metrics.json

Copy-Item reports\drift_report.html "reports\drift_report_cycle$Cycle.html" -Force
Copy-Item reports\drift.json "reports\drift_cycle$Cycle.json" -Force
Copy-Item reports\metrics.json "reports\metrics_cycle$Cycle.json" -Force

git add -A
git commit -m "cycle $Cycle"
git tag -f "cycle-$Cycle"