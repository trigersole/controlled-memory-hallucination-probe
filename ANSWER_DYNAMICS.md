# Answer development and paraphrase stability pilot

This is a new development diagnostic, not a rerun of the existing subspace or
shuffled-question experiments. It reuses the completed fictional adapters and facts.
No LoRA training occurs. Existing outputs are not modified.

## Measurements

Generate a greedy answer to the original question and three fixed, same-meaning
relation templates. Score the ORIGINAL generated answer's exact token IDs under
all four questions. Labels are normalized exact match against the fictional truth
table; gold and exposure are never detector inputs. Save all text for auditing
abstention, semantic alternatives and truncation (which are not automatically
relabelled). Empty original answers are reported and excluded from probing.

The initial implementation supports Llama. Decode hidden states at approximately
25%, 50%, 62.5%, 75%, 87.5%, and 100% of depth using the model's output head.
Apply final RMSNorm to intermediate states, but not again to the already normalized
last hidden state. Score each generated token at its PRECEDING position. EOS is
excluded. This is an untuned logit-lens approximation, not a calibrated measurement
of an intermediate layer's beliefs.

Features: final likelihood and entropy; first sampled depth with top-1 agreement;
fraction of sampled layers supporting the emitted token; top-token switches;
last sampled layer gain; layer log-probability variation; exact-normalized answer
agreement across paraphrases; fixed-answer support standard deviation/range and
trajectory distance across paraphrases. Unreached emergence is coded as 1.0;
persistence distinguishes it from a final-only match. Exact answer agreement is a
surface-form proxy, not semantic entropy. Answer length is a separate control.

## Protocol

Default: select 30 entities per exposure assignment per detector split (train and
validation), approximately 360 facts per adapter. All relations for selected
entities stay together. No detector test/OOD entities are read into evaluation.
Six fixed layer depths and logistic regression C=1 are development choices.
Train standardization and classifiers on A/train, evaluate A/validation and
B/validation; reverse. Report confidence, dynamics, stability, combined, length,
raw likelihood and negative entropy. Bootstrap validation entities 500 times with
paired combined-minus-confidence AUROC intervals. Save fitted coefficients and
per-example scores for subsequent matched-length/confidence-stratified audits.
Those audits and natural-benchmark transfer are NOT implemented in this pilot.
Do not interpret validation development results as independent confirmation.

This pipeline requires new forward passes: previous final-token caches cannot
recover per-token layer trajectories. Collection resumes per fact with guarded
code/config/fact/checkpoint manifests. Resubmit after a cluster timeout; no automatic
requeue. Do not run concurrent writers for the same source. Preserve/rename the
answer_dynamics_v1 directory before changing protocol or code mid-run.

## Cluster launch

The working configs/pilot_llama2_retrain.yaml exists on your cluster, not in this
checkout. Keep its actual model path and source/output settings. Do not substitute
pilot.yaml or the old concise-prompt config.

After transferring these new code files to your cluster checkout:

```bash
export PYTHON_BIN="$HOME/LLM_Haloscope/.venv/bin/python"
export PYTHONPATH="$PWD/src:$HOME/peft-probe-overlay"
mkdir -p slurm/logs
sbatch --export=ALL slurm/answer_dynamics.sbatch configs/pilot_llama2_retrain.yaml
```

The job collects A, then B, then performs CPU analysis. A shorter smoke run in a GPU
allocation can use `--entities-per-group 2` BEFORE `collect`; use a separate output
directory/config for smoke data to avoid mixing protocols.

Results: `<experiment.output_dir>/answer_dynamics_v1/development_metrics.json`,
`development_predictions.json`, `detectors.json`, and per-fact JSON under each
adapter directory. Optional base collection uses `collect --source base` and is
diagnostic only; the default analysis fits only A/B.

Proceed to a frozen real-data transfer implementation only if these development
features add value beyond confidence across adapters. The current code does not
claim transfer to TriviaQA/PopQA or general hallucination detection.
