# Final configuration (R0 + A3 + A5, 32K) on Validation. See configs/optimized_final.env.
& (Join-Path $PSScriptRoot 'run_config.ps1') (Join-Path $PSScriptRoot '..\configs\optimized_final.env')
exit $LASTEXITCODE
