# Frozen dynamics detector: confidence-matched audit

This CPU-only follow-up uses completed answer_dynamics_v1 artifacts. No model
loading, generation, LoRA training, classifier fitting or score-sign selection.
The original collection and analysis files remain unchanged.

The question: among answers that remain identical under all four equivalent
questions, do the EXISTING layer-development scores distinguish correctness
after controlling confidence, answer length and relation?

## Run on the cluster

```bash
git pull --ff-only origin main
export PYTHON_BIN="$HOME/LLM_Haloscope/.venv/bin/python"
export PYTHONPATH="$PWD/src:$HOME/peft-probe-overlay"
"$PYTHON_BIN" -m peft_probe.dynamics_matched --config configs/pilot_llama2_retrain.yaml
```

Alternatively submit the CPU-only job (no GPU requested):

```bash
mkdir -p slurm/logs
sbatch --export=ALL slurm/dynamics_matched.sbatch configs/pilot_llama2_retrain.yaml
```

The wrapper uses the existing MGPU-TC2 partition; if that partition prohibits
CPU-only allocations, specify an available CPU partition with `sbatch -p NAME`.
Use the existing cluster-local retrain config, not pilot.yaml or the old concise config.

Output under `<experiment.output_dir>/answer_dynamics_v1/matched_audit_v1/`:
- `matched_report.md`: compact summary.
- `matched_metrics.json`: sample counts, confidence balance, all methods, paired
  differences/intervals, matched fact IDs, and descriptive layer traces.

Archive mode is available without extracting files:
`python -m peft_probe.dynamics_matched --archive answer_dynamics_results.tar.gz --output audit_results`

## Fixed development protocol

- Verify collection completion, manifests, grades, answer agreement and saved
  cross-adapter scores against the frozen detector coefficients.
- Only validation examples are evaluated; training examples supply matching scales.
- Analyze A-trained scores on B-validation, then B-trained scores on A-validation.
- Require agreement=1 (exact normalized answer equality across four questions).
  Exclude any example whose original or paraphrased generation was truncated.
- Match correct to incorrect answers, without replacement, within the SAME relation
  and EXACT answer-token count. Require both log-probability and entropy to differ
  by at most 0.25 source-training standard deviations each. Maximize pair count,
  then minimize Euclidean standardized confidence distance. No detector scores or
  layer features enter matching. Outcomes enter only to construct opposite-label
  diagnostic pairs; this is not a deployable example-selection rule.
- Also report fixed 0.1 and 0.5 calipers as sensitivity analyses. Do not choose a
  preferred caliper based on favorable results. These choices are post-hoc
  development decisions, not a preregistration.
- Report ordinary AUROC within the matched subset AND pair accuracy (fraction of
  matched correct answers scoring above their incorrect partner; ties count 0.5).
- Resample target validation ENTITIES 500 times and redo the matching each time.
  Keep original training scales and detectors fixed. Differences versus confidence
  use the same draws. Intervals do not include detector-training uncertainty.
- Report unmatched stable examples and all validation examples for context. The
  post-matching confidence baseline and standardized pair gaps show remaining
  imbalance; caliper matching does not guarantee perfect confidence equality.
- Flag fewer than 20 pairs as a small sample (heuristic, not formal power analysis).
  Empty matches yield null metrics. Report valid bootstrap draws and bootstrap
  match counts; sparse overlap is NOT evidence that no internal signal exists.
- Layer means are descriptive only; no new layer/direction is selected or fitted.

This audit cannot establish novelty, causal mechanisms, base-model transfer,
TriviaQA transfer or independent confirmation. If tight matching leaves too few
pairs, gather more examples under a fixed protocol before drawing conclusions.
