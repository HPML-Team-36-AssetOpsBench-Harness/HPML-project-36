<#
Create the GPU VM that serves Qwen 3.5 9B with vLLM (run from Windows PowerShell).

    .\serving\gcp\create_vm.ps1                 # on-demand L4, for benchmark runs
    .\serving\gcp\create_vm.ps1 -Spot           # Spot L4, for development (can be preempted)
    .\serving\gcp\create_vm.ps1 -MachineType a2-highgpu-1g -Zones us-central1-a   # A100 40GB

L4 stock runs out per zone, so the script tries each zone in -Zones until one works.
The image is a Deep Learning VM with the NVIDIA driver preinstalled; no GPU driver work needed.
#>
param(
    [string]$Project = "hpml-team36",
    [string]$Name = "hpml-vllm",
    [string]$MachineType = "g2-standard-8",          # 1x L4 24GB, 8 vCPU, 32 GB RAM
    [string[]]$Zones = @("us-central1-a", "us-central1-b", "us-central1-c",
                         "us-east4-a", "us-east4-c", "us-east1-b", "us-east1-c", "us-west1-a", "us-west1-b"),
    [int]$DiskGb = 150,
    [string]$ImageFamily = "common-cu129-ubuntu-2204-nvidia-580",
    [switch]$Spot
)

$ErrorActionPreference = "Stop"
gcloud config set project $Project | Out-Null

$args_common = @(
    "compute", "instances", "create", $Name,
    "--machine-type=$MachineType",
    "--image-family=$ImageFamily",
    "--image-project=deeplearning-platform-release",
    "--boot-disk-size=${DiskGb}GB",
    "--boot-disk-type=pd-balanced",
    "--maintenance-policy=TERMINATE",
    "--metadata=install-nvidia-driver=True",
    "--labels=team=hpml36,purpose=vllm"
)
if ($Spot) {
    $args_common += @("--provisioning-model=SPOT", "--instance-termination-action=STOP")
}

foreach ($zone in $Zones) {
    Write-Host "Trying $zone ..."
    $out = & gcloud @args_common "--zone=$zone" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host $out
        Write-Host "`nCreated $Name in $zone. Save the zone:"
        Write-Host "    gcloud config set compute/zone $zone"
        Write-Host "Next: .\serving\gcp\copy_scripts.ps1 ; then gcloud compute ssh $Name"
        exit 0
    }
    $msg = ($out | Out-String)
    if ($msg -match "QUOTA|quota") {
        Write-Host $msg
        Write-Host "Quota error: request NVIDIA_L4_GPUS (or the GPU you chose) for this region in IAM & Admin > Quotas."
        exit 1
    }
    if ($msg -match "ZONE_RESOURCE_POOL_EXHAUSTED|does not have enough resources|stockout|not available in zone|not found") {
        Write-Host "  no capacity or machine type here, next zone"
        continue
    }
    Write-Host $msg
    exit 1
}
Write-Host "No zone had capacity. Try -Spot, other zones, or later."
exit 1
