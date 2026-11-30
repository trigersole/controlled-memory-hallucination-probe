#!/usr/bin/env bash
#SBATCH --partition=MGPU-TC2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=05:50:00
#SBATCH --output=slurm/logs/exposure-followup-%j.out
#SBATCH --error=slurm/logs/exposure-followup-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
CONFIG=${1:-configs/pilot_llama2_retrain.yaml}
PYTHON_BIN=${PYTHON_BIN:-$HOME/LLM_Haloscope/.venv/bin/python}
PEFT_OVERLAY=${PEFT_OVERLAY:-$HOME/peft-probe-overlay}
export PYTHONPATH="$PWD/src:$PEFT_OVERLAY"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

"$PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "GPU allocation required"'
for source in base adapter_a adapter_b; do
  "$PYTHON_BIN" -m peft_probe.exposure_followup --config "$CONFIG" recall --source "$source"
done
"$PYTHON_BIN" -m peft_probe.exposure_followup --config "$CONFIG" recall-report
"$PYTHON_BIN" -m peft_probe.exposure_followup --config "$CONFIG" signed
