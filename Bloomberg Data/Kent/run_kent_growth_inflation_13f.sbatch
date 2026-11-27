#!/bin/bash
#SBATCH --job-name=bbg-gi13
#SBATCH --output=kent-growth-inflation-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --account=torch_pr_110_general

set -euo pipefail
source "/scratch/$USER/venvs/kent/bin/activate"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd "$HOME/bloomberg_growth_inflation_13f/Thesis/Bloomberg Data/Kent"
python train_kent.py --workers 4 --output model_results/Kent_growth_inflation_13f
