# Run once after cloning (Windows PowerShell). Git for Windows runs .githooks/pre-commit
# with its bundled sh, and the hook finds python, py or python3 on its own.
git -C (Join-Path $PSScriptRoot '..') config core.hooksPath .githooks
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Host 'pre-commit guard installed'
