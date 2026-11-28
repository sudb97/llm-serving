# Phase B runbook

If the machine you opened is a container, stop it and launch a Cloud GPU VM instead. This plan needs a full Linux machine with root and systemd.

No VM is launched by writing this file.

The plan body uses **Qwen2.5-7B-Instruct** as the working name. These choices are still open: Qwen2.5-7B vs Mistral-7B, KEDA vs HPA, the exact 7B FP8 checkpoint, and whether lm-eval is installed on the laptop or only in the cloud. Do not treat a filename here as the decision.

## 1. Wallet and prices

Recheck the L4 price. The plan's check was about ₹49/hour before tax. Add about ₹2,352 of prepaid credits plus GST as a balance check, not as a 24-hour charge. Billing is per minute.

## 2. Launch

Launch two on-demand full Linux VMs, one L4 each, with root. Not a committed term. Not an A40 unless an L4 has already failed to fit 7B. SSH in. Confirm `systemctl` and root. If either is missing, stop those instances and launch Cloud GPU VMs. Record public and private IPs, GPU type, ₹/hour, and start time. Set alarms for 6 hours and 8 hours. Copy this repo onto both VMs.

## 3. Drivers and k3s

Install NVIDIA drivers and the NVIDIA Container Toolkit if they are not already there. Install k3s as the server on VM1 and as the agent on VM2. Then install the NVIDIA device plugin. `kubectl get nodes` should show two Ready nodes, and at least one node should advertise a GPU.

## 4. Serve 7B on one GPU

Apply `k8s/vllm-7b-deployment.yaml` and `k8s/vllm-7b-service.yaml`. One GPU. Do not split 7B across the two VMs. Time the wait until `/health` or `/v1/models` answers. The image name in the YAML is a placeholder. Do not pull it on the laptop.

## 5. Slurm and NCCL

Install Slurm on both VMs. Submit `slurm/job-bench.sh` and `slurm/job-nccl.sh` with `sbatch`. Run `scripts/nccl-multinode.sh` on the two VMs, over Ethernet. A lower number than the Phase A figure is the result, not a failed test.

## 6. Copy off and stop

Copy `results/` to `/mnt/d/Projects/llm-serving`. Stop both VMs in the dashboard. SSH disconnect does not stop billing. Record the rupees actually charged.

## Laptop check

On 28 Nov 2026, with the Slurm stack already stopped, the existing kind cluster `llm-dryrun` was started from the local `kindest/node` image. No GPU image was pulled. No VM was launched. The vLLM image was not pulled, and no vLLM pod was created.

`kubectl apply --dry-run=client -f` was run on each Phase B file. Saved stdout and stderr are in `results/k8s/local/2026-11-28/`. Each command exited 0:

- `deployment.apps/vllm-7b created (dry run)`
- `service/vllm-7b created (dry run)`
- `configmap/prometheus-scrape-note created (dry run)`
- `horizontalpodautoscaler.autoscaling/vllm-7b-draft created (dry run)`
- `scaledobject.keda.sh/vllm-7b-draft created (dry run)`

kind does not ship the KEDA API. The ScaledObject CRD was registered so that client dry-run could name the type. The KEDA controller was not installed, and no KEDA pod was started. KEDA vs HPA is still not chosen.

The cluster was then deleted. `kind get clusters` printed `No kind clusters found.`

## Autoscaler

`k8s/keda-scaledobject.yaml` and `k8s/hpa.yaml` are both drafts. Neither is chosen. The waiting-request metric name is confirmed on the day. Do not apply them on the laptop.
