#!/bin/bash
#SBATCH --job-name=nccl
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --gpus-per-node=1
# Cloud only. Do not submit on the laptop.
echo "job-nccl.sh is for Ethernet NCCL on the two real VMs"
hostname
date -Is
