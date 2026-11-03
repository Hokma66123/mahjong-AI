#!/bin/bash
#SBATCH --job-name=gae-check
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=gae-check-%j.log
#SBATCH --error=gae-check-%j.err

set -euo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/mahjong-zero/envs/mahjax"
# Submit from the root of THIS training repository, not the MahJax environment repo.
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
export MAHJONG_RUN_JAX_TESTS=1
hostname
nvidia-smi
python -c 'import jax, mahjax; print("JAX", jax.__version__, "MahJax", mahjax.__version__); print(jax.devices())'
python -m unittest discover -s tests -p 'test_jax_advantages.py' -v
