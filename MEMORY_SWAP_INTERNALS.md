# Internal computation in the original occupation-swap experiment

The original experiments showed a large causal transfer of the near source's learned occupation
to a person whose occupation was withheld. The seed 42 and seed 73 training runs showed sham-adjusted
exact forward-switch effects of 65.6 and 43.8 percentage points, respectively. This follow-up
uses those same adapter pairs and held-out questions to study the computation behind the effect.
It needs the saved original and swapped adapters, their evaluated answers, manifest, and design
from the completed occupation-swap experiment.

Earlier layer-wise answer dynamics and activation patching used the older exposed/withheld dataset.
Here the swap supplies a prespecified direction of change on the identical target question,
and a within-block sham supplies a control for changes induced by training elsewhere in the dataset.

## Measurements

Every existing question is evaluated in three modes on the same base weights and tokenizer.
The frozen base has its LoRA updates disabled. The original and swapped modes apply the corresponding
saved adapter. The target occupation is withheld in both training worlds. Occupations of both
near and competing sources are taught. The target's birthplace and organization are unchanged taught facts.

- Full answer score compares the original near source's job with the other source's job, including
  every answer token and EOS. For taught control facts the alternatives are the target's own value
  and the matching source's value.
- The layer-wise logit lens compares the logits of the first differing candidate tokens using the
  final RMSNorm and head. A shared answer prefix is provided to all modes.
- Relative L2 distances and cosine distances compare corresponding hidden states at the last token
  of the shared name prefix, last entity token, question prompt end, and candidate decision position.
  State 0 is the embedding, states 1 through L-1 are intermediate residuals, and state L is normalized.
- Within each mode, compare target-to-near-source cosine similarity with target-to-competing-source
  cosine similarity at matched occupation phrasings. Comparing with the base accounts for lexical
  similarity already present before fine-tuning.
- Counterfactual alignment compares the original-minus-swapped residual changes of the target and near
  source against the target and other source. A positive sham-adjusted alignment at the full entity
  or prompt end would support shared directional computation. Inspect its magnitude alongside the
  state distances and candidate evidence.
- Record each query head's attention mass from the decision token to the shared name prefix and
  remaining name tokens, using actual tokenizer offsets. Heads are indexed from zero in the report.

The attention forward uses eager attention to expose attention matrices on supported Transformers
Llama versions. Check the replay table against the saved original occupation margins before using the
internal results. The logit lens, representation similarity and attention measurements are descriptive.

## Interchange of learned components

Divide the decoder into four fixed contiguous depth bands. Independently replace the active
LoRA updates of the attention projections or the MLP projections within each band with the
corresponding updates of the other adapter. Test both directions using complete candidate-answer
scores. A full-model interchange is checked against both donor models' unmodified answer scores.
The ordinary LoRA base remains shared. This parameter intervention tests the contribution of
a group of learned updates in the hybrid network. Multiple bands can interact, so their effects
can exceed or cancel each other.

The target transfer and source recall shift are measured in the same direction as the original
experiment. Known-fact candidate preferences and absolute score drift measure collateral effects.
All prompts count. The primary descriptive trajectory is the sham-adjusted old-versus-new answer
evidence at each depth. The intervention effect averages the two directions and subtracts the
matched sham effect. Whole-block bootstrap intervals are conditional on the trained adapter pair.
The depth and head scans are exploratory, and replication should use the other training seed.

Profiles use all 128 families. The default interchange scan uses 32 complete matched blocks
(64 families) selected solely from the design seed, before observing results.

## Run on the cluster

```bash
mkdir -p slurm/logs
sbatch slurm/memory_swap_internals.sbatch configs/pilot_llama2_retrain.yaml --seed 42 --train-seed 42
```

Results:

```bash
run=outputs/llama2_7b_fictional_retrain/competing_memory_swap_v1/full/seed42_n128/internals_v1
cat "$run/REPORT.md"
```

The run writes `REPORT.md` after the descriptive stage and again after the intervention stage.
`summary.json`, `plans.json`, `sites.json`, and per-family JSON files support further analysis.
Each completed family is saved atomically. If a Slurm job times out, resubmit the identical command.
The manifest guards the base, tokenizer, adapters, code and block selection. Only missing families
are evaluated. To run just the descriptive stage first, add `--profile-only`; the same command
without that flag resumes the intervention stage. Add `--check` to validate source artifacts and
token alignment without loading model weights into GPU memory.

For the completed training seed 73 pair, replace `--train-seed 42` with `--train-seed 73`.
Its report lives under `seed42_n128_train73/internals_v1`.

## Interpretation

A similar directional logit-lens trajectory on source and target occupation questions, a positive
counterfactual alignment, and a localized interchange effect on both source and target with
preserved taught controls would support a shared learned contribution to recall and hallucination.
Any of these patterns can be absent. A broad interchange effect suggests distributed learned
contributions. A large attention change alone leaves its causal contribution unresolved.
The experiment studies the original controlled setting; general-purpose hallucination detection
requires independent evaluation on unseen entities, tasks and models.
