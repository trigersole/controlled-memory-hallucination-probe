#!/usr/bin/env bash
#SBATCH --job-name=memory-token-mlp
#SBATCH --partition=MGPU-TC2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=05:50:00
#SBATCH --output=slurm/logs/memory-token-mlp-%j.out
#SBATCH --error=slurm/logs/memory-token-mlp-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
CONFIG=${1:-configs/pilot_llama2_retrain.yaml}
if [[ $# -gt 0 ]]; then shift; fi
PYTHON_BIN=${PYTHON_BIN:-$HOME/LLM_Haloscope/.venv/bin/python}
export PYTHONPATH="$PWD/src:${PEFT_OVERLAY:-$HOME/peft-probe-overlay}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
test -f "$CONFIG" || { echo "Missing cluster config $CONFIG" >&2; exit 1; }
exec "$PYTHON_BIN" -m peft_probe.memory_swap_token_mlp --config "$CONFIG" "$@"
