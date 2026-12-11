#!/usr/bin/env bash
#SBATCH --job-name=eleven-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail
cd "${ECO_PACKAGE_DIR:-${SLURM_SUBMIT_DIR:?}}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"${ECO_PYTHON:-python3}" -B run.py evaluate --data "${ECO_DATA:-data}" \
    --output "${ECO_OUTPUT:-results/full}"
