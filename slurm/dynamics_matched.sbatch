#!/usr/bin/env bash
#SBATCH --partition=MGPU-TC2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/dynamics-matched-%j.out
#SBATCH --error=slurm/logs/dynamics-matched-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
CONFIG=${1:-configs/pilot_llama2_retrain.yaml}
PYTHON_BIN=${PYTHON_BIN:-$HOME/LLM_Haloscope/.venv/bin/python}
export PYTHONPATH="$PWD/src:${PEFT_OVERLAY:-$HOME/peft-probe-overlay}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
"$PYTHON_BIN" -m peft_probe.dynamics_matched --config "$CONFIG"
