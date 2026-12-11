#!/usr/bin/env bash
#SBATCH --job-name=eleven-train
#SBATCH --array=0-19
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00

set -euo pipefail
# Slurm executes a spool copy of this script. Submit from the package directory.
cd "${ECO_PACKAGE_DIR:-${SLURM_SUBMIT_DIR:?}}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

task="${SLURM_ARRAY_TASK_ID:?}"
variants=(raw vol_adjusted)
variant="${variants[task / 10]}"
k="$((task % 10 + 1))"
"${ECO_PYTHON:-python3}" -B run.py train --variant "$variant" --k "$k" \
    --workers "${SLURM_CPUS_PER_TASK:-4}" --data "${ECO_DATA:-data}" \
    --output "${ECO_OUTPUT:-results/full}"
