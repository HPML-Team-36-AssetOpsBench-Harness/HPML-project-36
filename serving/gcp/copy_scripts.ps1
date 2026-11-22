<#
Copy serving/vm/*.sh to the VM's home folder (run from the repo root in PowerShell).

    .\serving\gcp\copy_scripts.ps1
#>
param([string]$Name = "hpml-vllm")
$ErrorActionPreference = "Stop"
gcloud compute scp --recurse serving/vm "${Name}:~/"
if ($LASTEXITCODE -ne 0) { exit 1 }
# Files copied from Windows can arrive without the execute bit.
gcloud compute ssh $Name --command "chmod +x ~/vm/*.sh && ls -l ~/vm"
