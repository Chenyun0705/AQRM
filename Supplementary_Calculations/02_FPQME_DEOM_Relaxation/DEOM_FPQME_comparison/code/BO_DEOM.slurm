#!/bin/bash
#SBATCH -J BOscan
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=8G
#SBATCH -t 48:00:00
#SBATCH --array=0-8%4
#SBATCH -o logs/BO_%A_%a.out
#SBATCH -e logs/BO_%A_%a.err

set -e
cd "$SLURM_SUBMIT_DIR"

unset JEMALLOCPATH

/public/software/apps/anaconda3/5.3.1/bin/python -u BO_DEOM_array.py "$SLURM_CPUS_PER_TASK"
