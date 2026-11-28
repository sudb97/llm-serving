#!/bin/bash
#SBATCH --job-name=bench
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --gpus-per-node=1
# Cloud only. Do not submit on the laptop.
echo "job-bench.sh is for the two real VMs"
hostname
date -Is
