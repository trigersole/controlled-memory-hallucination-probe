# Controlled-memory PEFT probe

For the **fictional-LoRA exposure × answer correctness experiment**, see
[EXPOSURE_CORRECTNESS.md](EXPOSURE_CORRECTNESS.md). It reuses the trained A/B adapters,
replays matched correct/wrong answers, and compares learned subspaces with random
subspaces, update magnitude, length and likelihood controls. No new LoRA training is needed.

For the independent **TriviaQA LoRA activation-shift correctness experiment**, see
[FACTUAL_SHIFT.md](FACTUAL_SHIFT.md). It includes matched correct/incorrect LoRA
controls, disjoint adapter A/B facts, frozen direction selection, and held-out/OOD
answer evaluation. Its outputs are isolated from the synthetic experiment below.

This repository implements the pilot experiment discussed in the project chats:

1. Generate fictional facts with known truth values.
2. Assign every non-OOD fact to exactly one of two complementary LoRA adapters.
3. Independently split entities into probe train, validation, and test sets.
4. Generate answers from Adapter A, Adapter B, and the untouched base model.
5. save adapter-on and adapter-disabled **base-replay** hidden-state features.
6. Train matched correctness-only, shuffled-exposure, and genuine-exposure probes.
7. Remove the adapters and test transfer on TriviaQA and TruthfulQA.

Every expensive stage is resumable. LoRA training uses regular Trainer checkpoints, generation is
written in atomic shards, and probe training saves an atomic checkpoint after every epoch.

## Default choices

| Setting | Default | Alternatives |
|---|---|---|
| Base model | `Qwen/Qwen2.5-3B-Instruct` | Set any causal instruction model in YAML; the smoke config uses Qwen2.5-1.5B |
| GPU profile | One 24 GB GPU, 4-bit QLoRA | Set `load_in_4bit: false` on a 40–80 GB GPU; lower batch sizes for <=16 GB |
| Scope | Full pilot, 3,000 facts, five probe seeds | Use `configs/smoke.yaml` or reduce facts/seeds in a copied config |
| Main representation | Base replay | Adapter-on representations are included as a prespecified ablation |
| TruthfulQA | MC1 | `truthfulqa_mode: generation` enables conservative reference matching and excludes ambiguous rows |

Qwen is ungated, so the default does not require accepting a model license. Set `HF_TOKEN` only if
you change to a gated model.

## One-time cluster setup

From a login node in this repository:

```bash
module load python/3.11  # use the equivalent module on your cluster
bash scripts/setup_env.sh
export PYTHON_BIN="$PWD/.venv/bin/python"
export HF_HOME="${SCRATCH:-$PWD}/huggingface"
$PYTHON_BIN -m peft_probe --config configs/pilot.yaml validate
```

The environment script only creates `.venv` and installs this package. If your cluster supplies
PyTorch through a module or Conda, activate that environment and install with `pip install -e .`
instead, then point `PYTHON_BIN` to its Python executable.

## Submit the complete SLURM pipeline

```bash
export PYTHON_BIN="$PWD/.venv/bin/python"
export HF_HOME="${SCRATCH:-$PWD}/huggingface"
export SLURM_ACCOUNT=my_account      # omit if the cluster does not require it
bash slurm/submit_pipeline.sh configs/pilot.yaml
```

The submission script creates one self-requeuing job, suitable for QOS policies that permit only
one submitted job per user. It runs the stages sequentially:

```text
data -> adapters A/B -> synthetic features -> benchmark features -> intervention -> probes -> evaluation
```

Progress is stored in a configuration- and schema-keyed file under `slurm/state/`. The same job
ID requeues before its wall time and resumes the current stage from its application checkpoint.
Edit the resource header in `slurm/serial_pipeline.sbatch` if the cluster partition or limits
change.

### Refresh an older completed run after analysis-schema changes

The corrected-analysis job preserves generated data and LoRA adapters, archives the small prior
result JSON files, removes only regenerable features/probes/results, and rebuilds all affected
artifacts with checkpointed single-job execution:

```bash
sbatch slurm/rerun_corrected_analysis.sbatch configs/pilot_llama2.yaml
```

Use this only for a completed pre-schema-v3 run. Subsequent schema-v3 runs should use the normal
submission script.

### Compare final prompt and final answer tokens

To test whether mean pooling hides useful information, make a derived configuration from the
completed run. Keep the same `model`, `data`, and `lora` sections, then change/add:

```yaml
experiment:
  name: llama2_7b_memory_probe_last_tokens
  output_dir: outputs/llama2_7b_memory_probe_last_tokens
  source_output_dir: outputs/llama2_7b_memory_probe

collection:
  feature_modes: [base_replay, on_policy]
  feature_positions: [prompt_last, answer_last]
```

`prompt_last` is the final non-padding token of the complete formatted prompt. `answer_last` is
the final generated answer token after excluding padding and EOS (the `-2` token when EOS is
last). The two positions are indexed from the same hidden-state forward pass and receive separate
probes. An empty answer falls back to the prompt boundary and remains identifiable through its
saved `answer_tokens: 0` field.

The source run supplies the immutable facts and completed LoRA adapters. All new features,
checkpoints, probes, and results go to the new output directory. The code verifies that the
source and derived configurations have identical model, data, and LoRA settings.

Run the derived experiment as one resumable SLURM job:

```bash
bash slurm/submit_token_position_pipeline.sh configs/pilot_llama2_last_tokens.yaml
```

Result rows are named `base_replay__prompt_last`, `base_replay__answer_last`,
`on_policy__prompt_last`, and `on_policy__answer_last`. The original mean-pooled run is preserved.

### Preemption and wall-time recovery

- LoRA checkpoints are under `outputs/<run>/adapters/adapter_*/checkpoints/`.
- Synthetic and benchmark inference writes `shard_XXXXX.pt` atomically and skips finished shards.
- Probe checkpoints are `last_checkpoint.pt` files saved after every epoch.
- `_SUCCESS.json` is written only after a stage has completely finished.
- `_RUN.json` stores the full configuration and prevents artifacts from different configurations
  from being mixed; change `experiment.output_dir` when changing experiment settings.
- The serial SLURM job requests `--requeue` and requeues on the warning signal before wall time.

Simply resubmitting the pipeline or the failed stage resumes it. Do **not** pass `--force` unless
you intentionally want to recompute completed artifacts under the same configuration.

## Manual or interactive run

The same stages can be run without the submission helper:

```bash
CFG=configs/smoke.yaml
python -m peft_probe --config "$CFG" generate-data
python -m peft_probe --config "$CFG" train-adapter --adapter a
python -m peft_probe --config "$CFG" train-adapter --adapter b
python -m peft_probe --config "$CFG" collect-synthetic --source adapter_a
python -m peft_probe --config "$CFG" collect-synthetic --source adapter_b
python -m peft_probe --config "$CFG" collect-synthetic --source base
python -m peft_probe --config "$CFG" intervention-report
python -m peft_probe --config "$CFG" train-probes
python -m peft_probe --config "$CFG" adapter-transfer
python -m peft_probe --config "$CFG" collect-benchmark --benchmark trivia_qa
python -m peft_probe --config "$CFG" collect-benchmark --benchmark truthful_qa
python -m peft_probe --config "$CFG" evaluate --benchmark trivia_qa
python -m peft_probe --config "$CFG" evaluate --benchmark truthful_qa
```

For a quick integration check, use `configs/smoke.yaml`. It exercises the complete code path with
60 facts, one epoch, one probe seed, and 20 examples from each benchmark. It is not a scientific
run.

## Output layout

```text
outputs/<experiment>/
├── data/                       # truth table, assignments, entity splits
├── adapters/
│   ├── adapter_a/{checkpoints,final}/
│   └── adapter_b/{checkpoints,final}/
├── features/
│   ├── synthetic/{adapter_a,adapter_b,base}/shard_*.pt
│   └── benchmarks/{trivia_qa,truthful_qa}/shard_*.pt
├── probes/<feature_mode>/<variant>/seed_<n>/
└── results/
    ├── intervention_check.json
    ├── trivia_qa/{metrics.json,predictions.jsonl,risk_coverage_*.jsonl}
    └── truthful_qa/{metrics.json,predictions.jsonl,risk_coverage_*.jsonl}
```

`predictions.jsonl` retains every question, generated answer, label, confidence baseline, and probe
risk so analyses can be reproduced without rerunning the LLM.

## Scientific safeguards built into the code

- Adapter assignment and detector entity splits are independent.
- Adapter A/B have balanced alternating assignments within every relation.
- Adapter training questions and collection questions use disjoint templates.
- Withheld exposure is metadata, never a correctness label; answers are graded against the truth table.
- Both probes receive identical correctness examples, including untouched-base generations.
- Exposure loss applies only to A/B examples; base-model exposure is undefined and masked.
- Shuffled exposure is permuted within source, relation, and split.
- The full config stops before probe training if the exposed-minus-withheld accuracy gap is below 0.10.
- Real benchmark labels are used only after probe training.
- Results include log-probability and entropy baselines plus AUROC, AUPRC, Brier, ECE, AURC,
  risk–coverage curves, and paired bootstrap differences.

## Cross-adapter transfer diagnostic

The standard probe pools Adapter A, Adapter B, and base-model examples during training. To detect
an adapter-specific failure hidden by that pooling, run:

```bash
python -m peft_probe --config configs/pilot.yaml adapter-transfer
```

This trains the configured probe variants on Adapter A only (including early stopping), evaluates
on held-out entities from A and B, and then repeats in the B-to-A direction. Results are written to
`outputs/<run>/adapter_transfer/{metrics.json,predictions.jsonl,summary.md}`. The report also gives
the A/B correctness-agreement rate and metrics restricted to facts whose correctness labels agree.

This experiment measures **adapter-induced representation/distribution shift**, not pure domain
drift: both adapters contain complementary facts drawn from the same relations and generator. A
large cross-adapter degradation on the label-agreement subset is evidence that the detector learned
adapter-specific cues. A low A/B correctness-agreement rate instead indicates that much of the
change comes from the adapters producing different answers or errors. Testing true domain drift
requires a separate held-out relation, template family, or external dataset.

Interpret the feature modes separately: `base_replay` disables the adapter during feature
extraction, so its transfer gap mainly captures adapter-induced answer/content shift. `on_policy`
also retains the active adapter in the representation and can therefore reveal an additional
adapter-representation shift.

## Adapter-invariant correctness pattern

The adapter-invariant analysis searches for a correct-versus-hallucinated direction that has the
same orientation in A and B. It estimates adapter nuisance directions within correctness/relation
groups, projects those directions out, constructs the normalized common component of the separate
A and B correctness directions, and selects nuisance rank using synthetic validation only under an
adapter-identity leakage constraint.

It reports per-adapter synthetic test performance, adapter-identity AUROC, strict
leave-one-relation-out performance, and frozen TriviaQA/TruthfulQA transfer. It reuses existing
feature shards—including the multi-layer same-answer A/B replays—and does not run the language
model again:

```bash
sbatch slurm/adapter_invariant.sbatch \
  configs/pilot_llama2_last_tokens.yaml \
  configs/adapter_invariant.yaml
```

Results are written to
`outputs/<run>/adapter_invariant/v1/{metrics.json,patterns.pt,summary.md}`. A transferable pattern
should have positive A/B direction cosine, strong correctness AUROC within both adapters, adapter
identity AUROC near 0.5, and stable held-out-relation performance before natural benchmarks are
interpreted.

### Rotation-invariant multidimensional correctness subspace

The single-direction analysis can miss information that A and B encode with different axes or
signs. The multidimensional follow-up spans relation-conditioned correctness directions from both
adapters after projecting out conditional adapter nuisance. It scores examples by their squared
distance to the nearest A/B correct and incorrect prototypes inside that subspace. This score is
unchanged by rotations or sign flips of the fitted basis.

Rank selection and both scalar-risk and full-subspace adapter-leakage constraints use synthetic
validation only. TriviaQA and TruthfulQA labels remain final evaluation data:

```bash
sbatch slurm/adapter_invariant_subspace.sbatch \
  configs/pilot_llama2_last_tokens.yaml
```

Results are written to
`outputs/<run>/adapter_invariant_subspace/v1/{metrics.json,patterns.pt,summary.md}`.

#### Isolated concise-prompt ablation

The concise-prompt ablation reuses immutable facts and trained adapters but recollects all
synthetic and benchmark generations/features in a new output directory. Existing prompts and
artifacts are not modified. Synthetic detector train, validation, and test entities receive
disjoint question-template families, while synthetic and TriviaQA questions share the instruction
`Answer the question concisely.` TruthfulQA MC1 retains its required letter-only format.

Create the derived configuration on the machine that contains the original uncommitted Llama-2
configuration, then submit the dedicated resumable pipeline:

```bash
python scripts/create_prompt_aligned_config.py \
  configs/pilot_llama2_last_tokens.yaml \
  configs/pilot_llama2_concise_prompts.yaml

sbatch slurm/prompt_aligned_subspace.sbatch \
  configs/pilot_llama2_concise_prompts.yaml
```

By default the new run writes to the original `experiment.output_dir` with
`_concise_prompts` appended. The pipeline refuses to run if its output and source directories are
the same or if the expected concise instruction is absent.

TruthfulQA MC1 is the default because it gives deterministic labels. Generation mode is available,
but reference matching cannot reliably grade paraphrases; ambiguous generations are deliberately
excluded and grading coverage is reported. A publication-quality generation experiment should add
a prespecified human or validated judge protocol rather than silently treating unmatched text as
false.

## Controlled-memory cosine and subspace analysis

The memory-subspace stage tests whether TriviaQA errors align with the geometry created by the
controlled LoRA intervention. It deliberately excludes TruthfulQA. It reuses the completed
multi-layer prompt and same-answer replay features, so it does not run the LLM again.

For prompt-last, answer-last, and `answer_last - prompt_last` trajectories, it:

1. centers and L2-normalizes hidden states using synthetic training examples;
2. fits exposed-minus-withheld SVD subspaces on synthetic training entities only;
3. selects layers and ranks using synthetic validation exposure separation only;
4. evaluates cosine direction, signed subspace-centroid margin, and subspace energy on TriviaQA;
5. reports shuffled-label/pair and matched random direction/subspace controls;
6. compares against token entropy and the answer-last correctness probe with paired bootstraps.

TriviaQA labels never enter fitting or model selection. The same question and exact same replayed
answer are passed through both synthetic adapters, preventing answer wording from identifying
exposure. Run after the earlier geometry and same-answer comparison artifacts exist:

```bash
sbatch slurm/memory_subspace.sbatch \
  configs/pilot_llama2_last_tokens.yaml \
  configs/memory_subspace.yaml
```

The job is requeue-safe and checkpoints each completed representation. Its report is written to:

```text
outputs/llama2_7b_memory_probe_last_tokens/memory_subspace/answer_trajectory_v1/summary.md
```

## HaloScope baseline

HaloScope should be reported as an external baseline, not as one of the three matched probes. Its
official implementation is built around Llama-2 and OPT, custom attention/MLP hooks, and its own
generation and BLEURT/ROUGE labeling pipeline. This repository therefore does not label a simplified
Qwen reimplementation as “official HaloScope.” The benchmark shards retain base-model hidden states,
labels, and generations needed to add a validated Qwen port. For a faithful reproduction, run the
[official HaloScope repository](https://github.com/deeplearning-wisc/haloscope) with its supported
model and dataset setup and report it in a separate comparison block.

## Prompt-only hidden-space geometry

After a completed controlled-memory run, the optional geometry pipeline maps the representation
space without changing the adapters, probe outputs, or existing result report. It collects
prompt-only activations at multiple layers, forms same-fact paired deltas
`h_exposed - h_withheld`, and fits the memory subspace only on the synthetic training split.

The analysis reports subspace dimensionality, held-out and relation stability, k-nearest-neighbor,
nearest-centroid and Mahalanobis separation, linear CKA, RBF MMD, principal-angle overlap with
benchmark correctness directions, and benchmark error ranking along both the oriented memory
direction and full-subspace energy. Shuffled exposure labels, shuffled pairs, and matched random
directions/subspaces are included as controls.

Submit it only after the normal or corrected probe pipeline has completed:

```bash
sbatch slurm/geometry_pipeline.sbatch configs/pilot_llama2.yaml configs/geometry.yaml
```

It remains compatible with a one-submitted-job QOS. Atomic feature shards and the SLURM state file
make it safe to requeue or resubmit. Results are isolated under:

```text
outputs/<experiment>/geometry/multilayer_v1/results/
├── geometry_metrics.json
├── geometry_summary.md
└── memory_subspaces.pt
```

## Before/after LoRA principal-subspace analysis

The training-shift pipeline runs each synthetic factual evaluation prompt through the base model,
LoRA A, and LoRA B. It keeps inputs exactly matched and reports two complementary views:

- centered PCA overlap of the dominant factual-prompt activations before and after fine-tuning;
- SVD of the paired changes `LoRA hidden state - base hidden state`, including A/B principal
  angles and exposed-versus-withheld test separation.

All bases are fitted on the synthetic detector-training split. The detector test split is used only
for measuring exposure separation; natural benchmark labels are not used. Existing features and
reports are untouched because artifacts are isolated under `geometry/training_shift_v1`.

Run after both adapters and the synthetic facts are complete:

```bash
sbatch slurm/training_shift.sbatch configs/pilot.yaml configs/training_shift.yaml
```

The main outputs are:

```text
outputs/<experiment>/geometry/training_shift_v1/results/
├── training_shift_metrics.json
├── training_shift_summary.md
└── training_shift_subspaces.pt
```

To repeat the identical before/after analysis after the model has processed both the question and
its canonical correct answer, use the answer-conditioned configuration:

```bash
sbatch slurm/training_shift.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/training_shift_answer.yaml
```

This teacher-forces exactly the same question and answer through base, LoRA A, and LoRA B and reads
the final answer token. It does not generate new responses or modify the prompt-only run. Results
are isolated under:

```text
outputs/<experiment>/geometry/training_shift_qa_answer_last_v1/results/
```

## Matched HaloScope-style comparison

The optional matched comparison does **not** claim to be an official HaloScope reproduction.
Instead, it implements HaloScope-style centered, singular-value-weighted PCA direct projection and
compares it with the controlled-memory direction under matched conditions. Both methods use the
same Llama model, saved generations, grading labels, layers, stratified wild/validation/test split,
and validation-only layer/rank selection.

Two tracks are reported:

- prompt-only representations for both methods;
- answer-conditioned representations obtained by replaying the exact saved answer text, without
  generating a new answer. The controlled synthetic comparison replays the same base-model answer
  through both adapters so answer wording cannot identify exposure.

Run this only after the geometry pipeline has completed:

```bash
sbatch slurm/haloscope_comparison.sbatch \
  configs/pilot_llama2.yaml \
  configs/geometry.yaml \
  configs/haloscope_comparison.yaml
```

Collection is atomically sharded, the analysis caches its answer-conditioned memory subspaces and
each completed benchmark, and one self-requeuing job remains compatible with a one-job QOS. The
primary report is written to:

```text
outputs/<experiment>/comparisons/haloscope_matched_v1/results/matched_summary.md
```

Official HaloScope should still be reported separately using its authors' repository. In
particular, their full method trains a classifier from PCA-derived pseudo-memberships; the matched
comparison here deliberately reports the direct-projection component so that data access and test
inputs remain explicit.

## Frozen confidence gate

The confidence-gate analysis reuses saved adapter and benchmark generations. It selects between
token log-probability and token entropy, and fits one error-rejection cutoff, using synthetic
validation labels only. That rule is then frozen for synthetic test and natural benchmark
evaluation. It also reproduces the paired same-fact exposed-versus-withheld confidence gap with an
entity bootstrap.

```bash
sbatch slurm/confidence_gate.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/confidence_gate.yaml
```

No model inference or retraining is performed. Results are isolated under
`outputs/<experiment>/results/confidence_gate_v1/`.

## Cross-model normalized answer support

This isolated pipeline treats base, LoRA A, and LoRA B as controlled model interventions. For each
saved candidate response it teacher-forces the exact same question and answer through all three
models. Each score is a contextual support margin: the likelihood of the same answer under its
actual question minus its average likelihood under deterministic relation-matched shuffled
questions. This cancels answer wording, length, and generic answer-prior effects without natural
labels. Model
and feature selection use only synthetic train/validation records, including leave-one-relation-out
and candidate-source leakage checks. TriviaQA labels are evaluation-only; TruthfulQA is excluded
from this analysis.

```bash
sbatch slurm/cross_model_support.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/cross_model_support.yaml
```

The job is resumable by evaluator and by atomic data shard. It reuses saved generations, does not
generate new responses or train the LoRAs, and writes only under
`outputs/<experiment>/analysis/cross_model_support_v3/`.

After the v3 report exists, evaluate a label-free rank-normalized gate at coverage levels fixed in
advance. This stage performs no model inference and uses entity-bootstrap confidence intervals:

```bash
sbatch slurm/cross_model_rank_gate.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/cross_model_support.yaml \
  configs/cross_model_rank_gate.yaml
```

The report compares the selected intervention detector against token entropy, token log-probability,
base-only contextual support, and mean/max base–A–B contextual support using paired bootstrap
differences. Results are written to
`outputs/<experiment>/analysis/cross_model_support_v3/rank_gate_v2/report.md`.

### Max-versus-base significance and hard-control audit

The pairwise v3 rank report adds a predeclared entity-bootstrap comparison of maximum base/A/B
contextual support against base-only contextual support. It reuses the completed v3 features and
does not run model inference:

```bash
sbatch slurm/cross_model_rank_gate.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/cross_model_support.yaml \
  configs/cross_model_rank_gate_pairwise.yaml
```

Results are isolated under
`outputs/<experiment>/analysis/cross_model_support_v3/rank_gate_v3/`.

To test whether contextual support only works against easy random controls, run the separate
hard-control configuration. It uses eight controls chosen as the lexically nearest questions among
a deterministic pool of 256 questions from the same dataset, split, and relation. It neither
overwrites nor reuses the original support shards:

```bash
sbatch slurm/cross_model_support.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/cross_model_support_hard_controls.yaml
```

Then evaluate its fixed-coverage rankings and paired differences:

```bash
sbatch slurm/cross_model_rank_gate.sbatch \
  configs/pilot_llama2_concise_prompts.yaml \
  configs/cross_model_support_hard_controls.yaml \
  configs/cross_model_rank_gate_pairwise.yaml
```

The hard-control artifacts are written under
`outputs/<experiment>/analysis/cross_model_support_v3_hard_controls/`. The hard-control support job
is resumable by evaluator and shard, but requires new teacher-forced scoring because the control
questions differ.

Alternatively, submit the complete resumable audit as one SLURM job:

```bash
sbatch slurm/contextual_support_audit.sbatch \
  configs/pilot_llama2_concise_prompts.yaml
```

This first computes the max-versus-base comparison from the existing control run, then performs the
isolated hard-control base/A/B replays, selection, and paired rank analysis. The job requeues near
the time limit and resumes from completed evaluator shards.

### Base-only transfer to PopQA

PopQA provides a second natural, open-domain factual QA evaluation with explicit relation and
subject-popularity metadata. The isolated base-only pipeline generates PopQA answers, scores each
fixed answer against eight lexically hard questions from the same relation, and reports both the
overall selective-prediction result and performance by popularity quartile:

```bash
sbatch slurm/popqa_base_contextual_support.sbatch \
  configs/pilot_llama2_concise_prompts.yaml
```

The existing experiment configuration is used only to select the same base model and concise prompt.
No adapters are loaded, and existing synthetic, TriviaQA, and cross-model artifacts are not changed.
The job is resumable by stage and atomic shard. Its final report uses PopQA's normalized-alias
containment (golden-match) grading and is written to
`outputs/<experiment>/analysis/base_contextual_transfer_v1/results/pop_qa/golden_match_report.md`.

Runs completed before golden-match grading was added can be regraded without model inference:

```bash
sbatch slurm/popqa_regrade.sbatch \
  configs/pilot_llama2_concise_prompts.yaml
```
