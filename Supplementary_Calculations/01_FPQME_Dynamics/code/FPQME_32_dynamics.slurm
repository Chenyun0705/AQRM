#!/bin/bash
#SBATCH --job-name=FPQME32
#SBATCH --array=0-15%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%A_%a.out
#SBATCH --error=logs/%A_%a.err

set -euo pipefail
# Run sbatch from the directory containing this script and the Python file.
cd "${SLURM_SUBMIT_DIR}"

# If your cluster needs a module/Conda environment, activate it before sbatch,
# or insert your existing module load / conda activate commands here.
# No cluster-specific partition/account/module is assumed.
PYTHON_BIN="${PYTHON_BIN:-python}"
RESULT_ROOT="${RESULT_ROOT:-results_${SLURM_ARRAY_JOB_ID}}"

# Defaults match the uploaded dynamics script; use environment variables to
# override these only for a quick test or a deliberately modified calculation.
NCUT="${NCUT:-100}"
TMAX="${TMAX:-1500.0}"
NT="${NT:-15001}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
JOINT_EVERY="${JOINT_EVERY:-50}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export BLIS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Job array=${SLURM_ARRAY_JOB_ID} task=${SLURM_ARRAY_TASK_ID} host=$(hostname)"
echo "Results: ${RESULT_ROOT}"
"${PYTHON_BIN}" -u FPQME_32_dynamics_server.py \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --output-root "${RESULT_ROOT}" \
    --ncut "${NCUT}" --tmax "${TMAX}" --nt "${NT}" \
    --chunk-size "${CHUNK_SIZE}" --joint-every "${JOINT_EVERY}" \
    --oscillator-state vacuum --spin-state up \
    --threads "${SLURM_CPUS_PER_TASK}"
