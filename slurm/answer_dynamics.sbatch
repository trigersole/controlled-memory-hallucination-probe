#!/usr/bin/env bash
#SBATCH --partition=MGPU-TC2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=05:50:00
#SBATCH --output=slurm/logs/answer-dynamics-%j.out
#SBATCH --error=slurm/logs/answer-dynamics-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
CONFIG=${1:-configs/pilot_llama2_retrain.yaml}
PYTHON_BIN=${PYTHON_BIN:-$HOME/LLM_Haloscope/.venv/bin/python}
export PYTHONPATH="$PWD/src:${PEFT_OVERLAY:-$HOME/peft-probe-overlay}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
test -f "$CONFIG"
for source in adapter_a adapter_b; do
  "$PYTHON_BIN" -m peft_probe.answer_dynamics --config "$CONFIG" collect --source "$source"
done
"$PYTHON_BIN" -m peft_probe.answer_dynamics --config "$CONFIG" analyze
