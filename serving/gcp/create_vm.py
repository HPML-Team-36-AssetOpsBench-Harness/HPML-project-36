"""Create the GPU VM that serves Qwen 3.5 9B with vLLM. Runs anywhere gcloud does (Windows, macOS, Linux).

    python serving/gcp/create_vm.py           # on-demand L4, for benchmark runs
    python serving/gcp/create_vm.py --spot    # Spot L4, for development (can be preempted)

Our organization forbids external IPs on VMs, so the VM has none: SSH goes through IAP (a firewall
rule opens port 22 to Google's IAP range only) and downloads go out through Cloud NAT. The script
creates the rule and the NAT once, then tries zones until one has L4 capacity.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

ZONES = ["us-central1-a", "us-central1-b", "us-central1-c", "us-east4-a", "us-east4-c",
         "us-east1-b", "us-east1-c", "us-west1-a", "us-west1-b"]
IAP_RANGE = "35.235.240.0/20"
GCLOUD = shutil.which("gcloud") or "gcloud"  # gcloud.cmd on Windows


def gcloud(*args: str) -> tuple[bool, str]:
    r = subprocess.run([GCLOUD, *args], capture_output=True, text=True)
    return r.returncode == 0, r.stdout + r.stderr


def need(ok_out: tuple[bool, str]) -> None:
    ok, out = ok_out
    if not ok:
        sys.exit(out)


def ensure_network(network: str, region: str) -> None:
    if not gcloud("compute", "firewall-rules", "describe", "allow-iap-ssh")[0]:
        print("firewall: SSH from IAP only")
        need(gcloud("compute", "firewall-rules", "create", "allow-iap-ssh", f"--network={network}",
                    "--direction=INGRESS", "--action=allow", "--rules=tcp:22", f"--source-ranges={IAP_RANGE}"))
    if not gcloud("compute", "routers", "describe", f"nat-router-{region}", f"--region={region}")[0]:
        print(f"Cloud NAT in {region}")
        need(gcloud("compute", "routers", "create", f"nat-router-{region}", f"--network={network}",
                    f"--region={region}"))
        need(gcloud("compute", "routers", "nats", "create", f"nat-{region}", f"--router=nat-router-{region}",
                    f"--region={region}", "--auto-allocate-nat-external-ips", "--nat-all-subnet-ip-ranges",
                    "--min-ports-per-vm=1024"))  # default 64 drops parallel downloads (truncated wheels)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default="hpml-team36")
    p.add_argument("--name", default="hpml-vllm")
    p.add_argument("--machine-type", default="g2-standard-8", help="1x L4 24 GB, 8 vCPU, 32 GB RAM")
    p.add_argument("--zones", default=",".join(ZONES))
    p.add_argument("--network", default="default")
    p.add_argument("--disk-gb", type=int, default=150)
    p.add_argument("--image-family", default="common-cu129-ubuntu-2204-nvidia-580")
    p.add_argument("--spot", action="store_true")
    a = p.parse_args()

    need(gcloud("config", "set", "project", a.project))
    need(gcloud("services", "enable", "compute.googleapis.com", "iap.googleapis.com"))
    create = ["compute", "instances", "create", a.name, f"--machine-type={a.machine_type}",
              f"--network={a.network}", "--no-address", f"--image-family={a.image_family}",
              "--image-project=deeplearning-platform-release", f"--boot-disk-size={a.disk_gb}GB",
              "--boot-disk-type=pd-balanced", "--maintenance-policy=TERMINATE",
              "--metadata=install-nvidia-driver=True", "--labels=team=hpml36,purpose=vllm"]
    if a.spot:
        create += ["--provisioning-model=SPOT", "--instance-termination-action=STOP"]

    for zone in a.zones.split(","):
        ensure_network(a.network, zone.rsplit("-", 1)[0])
        print(f"trying {zone} ...")
        ok, out = gcloud(*create, f"--zone={zone}")
        if ok:
            gcloud("config", "set", "compute/zone", zone)
            print(f"created {a.name} in {zone} (saved as the default zone)")
            return
        if any(s in out for s in ("ZONE_RESOURCE_POOL_EXHAUSTED", "does not have enough resources", "stockout",
                                  "does not exist in zone")):
            print("  no capacity (or no such machine type) here, next zone")
            continue
        hint = ("\nFor --spot the quota is PREEMPTIBLE_NVIDIA_L4_GPUS; try without --spot."
                if "quota" in out.lower() else "")
        sys.exit(out + hint)
    sys.exit("No zone had capacity. Try without --spot, other zones, or later.")


if __name__ == "__main__":
    main()
