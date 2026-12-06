#!/bin/bash
#SBATCH --job-name=bc-check
#SBATCH --partition=gpudebug
#SBATCH --qos=gpudebug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=bc-check-%j.log
#SBATCH --error=bc-check-%j.err
set -euo pipefail
module load anaconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/mahjong-zero/envs/mahjax"
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
hostname
nvidia-smi
test "$(git -C "$HOME/mahjong-zero/src/mahjax" rev-parse HEAD)" = 773e9efaf8f6c3fad5ada1b98b567e28e3cfedee
git -C "$HOME/mahjong-zero/src/mahjax" diff --exit-code HEAD -- mahjax
python -m unittest discover -s tests -p 'test_bc_policy.py' -v
python -m unittest discover -s tests -p 'test_bc_artifacts.py' -v
export MAHJONG_RUN_BC_OBS_TESTS=1
python -m unittest discover -s tests -p 'test_bc_observation.py' -v
export MAHJONG_RUN_JAX_TESTS=1
python -m unittest discover -s tests -p 'test_jax_advantages.py' -v
RUN_NAME="${BC_RUN_NAME:-bc-check-$SLURM_JOB_ID}"
python -m mahjong_zero.verify_bc   --checkpoint "$HOME/mahjong-zero/assets/bc_v2_g186.pkl"   --upstream-root "$HOME/mahjong-zero/src/TanyaoDojo-0ea35103c7cb2a17e8775b582488e13a666b4bcb"   --output "runs/$RUN_NAME" --hands 2
python scripts/check_bc_artifacts.py "runs/$RUN_NAME"
