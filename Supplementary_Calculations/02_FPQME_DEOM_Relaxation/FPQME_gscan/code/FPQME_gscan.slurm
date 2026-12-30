#!/bin/bash
#SBATCH --job-name=FPQMEgscan
#SBATCH --array=0-62%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RESULT_ROOT="${RESULT_ROOT:-gscan_results_${SLURM_ARRAY_JOB_ID}}"
NCUT="${NCUT:-100}"
TMAX="${TMAX:-1500.0}"
NT="${NT:-15001}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
JOINT_EVERY="${JOINT_EVERY:-50}"
HOLD_TIME="${HOLD_TIME:-100.0}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export BLIS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
echo "Job array=${SLURM_ARRAY_JOB_ID}, task=${SLURM_ARRAY_TASK_ID}, host=$(hostname)"
echo "Results: ${RESULT_ROOT}"
"${PYTHON_BIN}" -u FPQME_gscan_server.py \
    --task-id "${SLURM_ARRAY_TASK_ID}" --output-root "${RESULT_ROOT}" \
    --ncut "${NCUT}" --tmax "${TMAX}" --nt "${NT}" \
    --chunk-size "${CHUNK_SIZE}" --joint-every "${JOINT_EVERY}" \
    --hold-time "${HOLD_TIME}" --threads "${SLURM_CPUS_PER_TASK}" \
    --stop-on-invalid-spin
