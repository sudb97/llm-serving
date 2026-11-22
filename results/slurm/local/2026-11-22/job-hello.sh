#!/bin/bash
#SBATCH --job-name=hello
#SBATCH --output=/logs/slurm-%j.out
#SBATCH --partition=debug
#SBATCH --ntasks=1
hostname
date -Is
exit 0
