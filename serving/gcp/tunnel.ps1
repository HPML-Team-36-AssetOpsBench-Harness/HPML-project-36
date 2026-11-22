<#
Forward localhost:8000 on this laptop to the vLLM server on the VM, so the harness can
reach it at http://localhost:8000/v1. The server listens on the VM's 127.0.0.1 only, so no
firewall rule is opened. Keep this window open while runs are going.

    .\serving\gcp\tunnel.ps1
#>
param([string]$Name = "hpml-vllm", [int]$Port = 8000)
gcloud compute ssh $Name -- -N -L "${Port}:localhost:${Port}"
