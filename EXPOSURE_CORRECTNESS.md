# Exposure and answer correctness experiment

The question is: **do fictional-LoRA subspaces distinguish an answer's correctness,
or mainly whether the adapter was trained on the fact?** This experiment reuses the
existing fictional facts and complementary A/B adapters. It does not train LoRA.

## What is added

For every assigned fact, supply its true answer and one wrong answer from the same
relation's value list. Prefer the same tokenizer length, then word count; resolve
ties deterministically without model scores. Replay identical saved token IDs
through base, adapter A and adapter B. Each fact therefore contributes:

| Adapter exposure | Supplied answer | Purpose |
|---|---|---|
| Exposed | Correct | Correct answer to a trained fact |
| Exposed | Wrong | Does the signal reject a wrong answer despite exposure? |
| Withheld | Correct | Correctness without training exposure |
| Withheld | Wrong | Comparison for the withheld correct answer |

“Correct” comes from the fictional truth table, not from model generation.
“Exposed” means included in that adapter's training; it does not prove recall.
Unassigned/OOD facts are excluded because they cannot form this complementary design.

The representation is the last answer-token hidden state, with no EOS appended.
Features are saved in float32; the model still uses the precision in the original
config. Deltas are calculated in float64 during analysis.

## Run on the machine containing the completed adapters

Use the **original fictional A/B experiment config**, not `factual_shift.yaml`.
The following example assumes those adapters belong to `configs/pilot.yaml`;
replace that path with the config actually used for your completed run.

```bash
python -m peft_probe.exposure_correctness --config configs/pilot.yaml prepare
python -m peft_probe.exposure_correctness --config configs/pilot.yaml collect --source base
python -m peft_probe.exposure_correctness --config configs/pilot.yaml collect --source adapter_a
python -m peft_probe.exposure_correctness --config configs/pilot.yaml collect --source adapter_b
python -m peft_probe.exposure_correctness --config configs/pilot.yaml analyze
```

Install the project in the existing experiment environment (`pip install -e .`) if
needed. All commands accept `--settings configs/exposure_correctness.yaml`.
Start by running the default final-layer, rank-8 protocol. These are explicit new
defaults, not a claim that prior results selected this layer/rank. Set a previously
agreed layer/rank **before** running the experiment if those differ. Changing the
protocol requires a new `run_name`; do not select the best test layer afterward.

Output is isolated under:
`<experiment.output_dir>/exposure_correctness/exposure_correctness_v1/`.
Existing features and training outputs are not overwritten. The optional existing
`experiment.source_output_dir` mechanism can point to a compatible completed run.

Collection resumes by validating each saved shard against its exact ordered row
IDs, corpus digest, model identity and adapter-weight hashes. Missing shards are
rebuilt. Corrupt shards fail explicitly: remove only the identified corrupt shard
and rerun that source. If facts, settings or weights changed, use a new run name.
Do not run two collectors for the same source concurrently.
Base identity uses the resolved Hugging Face commit or hashes of local checkpoint
files. Collector code changes also require a new run name, preventing mixed versions.
Loading the model still occurs when resuming a completed source to verify identity.

## What the analysis does

Fit two uncentered SVD bases using **training entities and correct candidates only**:

1. **Exposure basis:** exposed-adapter minus withheld-adapter hidden states.
2. **Adapter/base basis:** exposed-adapter minus base hidden states.

These are newly fitted controlled bases; this does not silently import or exactly
reproduce an old cached basis. Both are applied to each adapter's **adapter-minus-base
delta** so that all four cells have separate scores. An exposed-minus-withheld
delta by itself cannot give independent exposed and withheld scores.

For each basis, report projected squared energy and its fraction of total delta
energy. Compare with total energy, five fixed-seed random orthonormal subspaces of
the same rank, answer token/word counts, base answer likelihood and adapter answer
likelihood. All controls use the same candidates and hidden-state deltas. Rank
deficiency fails explicitly rather than silently changing the rank.

One validation-only sign per method and target (correctness or exposure) is shared
across adapters and test cells. This avoids choosing a favorable sign within each
test subgroup. Raw cell means and the signs are saved for interpretation.

`results/metrics.json` contains:

- `cells`: counts and raw score means for all four conditions, A/B separately and pooled.
- `correctness`: correct-versus-wrong ranking within the same question, separately
  for exposed/withheld and adapter A/B, then pooled.
- `exposure`: exposed-versus-withheld ranking for the exact same question and answer,
  separately for correct and wrong candidates. These comparisons necessarily pair A/B.
- `per_adapter_exposure_auroc`: exposure discrimination within A and within B,
  conditional on correctness (unpaired across different facts).
- `exact_length_matched_correctness`: the correctness comparison restricted to pairs
  with identical answer token lengths.
- Pooled AUROC, within-question pair accuracy (ties get half credit), entity-clustered
  bootstrap 95% intervals and paired differences against controls. Intervals describe
  entity sampling variation for these fixed adapters, not training-seed uncertainty.

`scores_layer_*.json` preserves individual scores; `bases_layer_*.npz` preserves the
fitted and random bases. A `_SUCCESS.json` marker denotes completed analysis.

## How to interpret the result

| Observation | Supported interpretation |
|---|---|
| Strong exposure ranking; correctness near chance | Signal primarily tracks exposure |
| Correctness ranking beats length, likelihood and random controls | Evidence for a correctness-related signal in this setting |
| High projected energy but weak normalized fraction | Overall update magnitude may explain the signal |
| Learned and random subspaces perform similarly | No evidence that these particular directions are special |
| A/B disagree or matched-length performance collapses | Investigate adapter or length effects before making a general claim |

Do not call a signal “better” just from point estimates: inspect paired differences
and intervals, both adapters, and raw means. The controls and multiple reported
metrics are diagnostics, not multiple chances to select a winning test result.

This is a forced-answer diagnostic, not free-generation accuracy, proof of causal
knowledge storage, or evidence of generalization to real-world QA. Subsequent work
would repeat a frozen protocol across training seeds and test transfer on independent
data. No new GPU measurements are implied by this code change.
