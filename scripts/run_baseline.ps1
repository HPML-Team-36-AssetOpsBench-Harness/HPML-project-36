# Baseline R0 on Validation. See configs/baseline_r0.env.
& (Join-Path $PSScriptRoot 'run_config.ps1') (Join-Path $PSScriptRoot '..\configs\baseline_r0.env')
exit $LASTEXITCODE
