# Windows PowerShell version of run_config.sh: run the label_once serving benchmark on
# Validation for one config in configs/.
#
#     powershell -ExecutionPolicy Bypass -File scripts\run_config.ps1 configs\optimized_final.env
#
# Needs: a running vLLM server started with the SERVER_* settings of the same config
# (the script prints the launch command), VLLM_BASE_URL pointing at it, and the private
# inputs TAGS_FILE and EXAMPLE_RUNS plus the .env paths described in README.md.
# Test evaluation is sealed and goes through evaluation/run_final.py only.
param(
    [Parameter(Mandatory = $true, HelpMessage = 'configs\<name>.env')]
    [string]$Config
)
$ErrorActionPreference = 'Stop'

# Read KEY=VALUE lines the way `source` would for these simple files: skip comments and
# blank lines, honor one pair of surrounding quotes, and drop trailing "# ..." comments.
$cfg = @{}
foreach ($line in Get-Content -LiteralPath (Resolve-Path -LiteralPath $Config)) {
    $line = $line.Trim()
    if (-not $line -or $line.StartsWith('#')) { continue }
    $key, $value = $line -split '=', 2
    $value = $value.Trim()
    if ($value -match '^"([^"]*)"' -or $value -match "^'([^']*)'") {
        $value = $Matches[1]
    } else {
        $value = ($value -replace '\s+#.*$', '').Trim()
    }
    $cfg[$key.Trim()] = $value
}

Write-Host 'Server launch on the VM (fresh process):'
Write-Host '  source ~/vm/benchmark.env'
Write-Host "  MAX_LEN=$($cfg.SERVER_MAX_LEN) MAX_SEQS=$($cfg.SERVER_MAX_SEQS) GPU_UTIL=0.965 bash ~/vm/serve.sh $($cfg.SERVER_PRESET)"

$required = @{
    VLLM_BASE_URL = 'set VLLM_BASE_URL, e.g. http://127.0.0.1:8000/v1 through the IAP tunnel'
    TAGS_FILE     = 'set TAGS_FILE to the frozen tags JSON'
    EXAMPLE_RUNS  = 'set EXAMPLE_RUNS to the frozen training example runs'
}
foreach ($name in $required.Keys) {
    if (-not [Environment]::GetEnvironmentVariable($name)) { throw "${name}: $($required[$name])" }
}

$name = $env:RUN_NAME
if (-not $name) { $name = "$($cfg.RUN_LABEL)-$((Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ'))" }
$flags = @(-split $cfg.HARNESS_FLAGS)

Push-Location (Join-Path $PSScriptRoot '..')
try {
    & uv run --locked python -m profiling.serving_bench run `
        --stage $cfg.STAGE --backend vllm --preset $cfg.SERVER_PRESET `
        --max-model-len $cfg.SERVER_MAX_LEN --cache-state $cfg.CACHE_STATE --threads $cfg.THREADS `
        @flags `
        --tags-file $env:TAGS_FILE --examples-run $env:EXAMPLE_RUNS `
        --name $name --checkpoint
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
