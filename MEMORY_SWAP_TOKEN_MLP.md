# Token-specific early MLP interchange

The first occupation-swap experiment and its training-seed replication showed
sham-adjusted target margin effects of 14.234 and 12.068 log units. The first
eight MLP layers produced the largest causal intervention in both trained
adapter pairs (9.183 and 6.592 log units). The other parameter bands had
smaller individual effects. This experiment tests where in the input sequence
those learned MLP updates contribute to the incorrect occupation assignment.

## Intervention

Reuse the same frozen base, trained adapter pairs, prespecified 32 matched
blocks, held-out prompts and full-answer candidate scores as the completed
`memory_swap_internals` scan. At each MLP in the first depth band, compute
the MLP output using both adapters on the current incoming state of the
hybrid model. Use the donor output at the specified token positions and
the recipient output at all other positions. The donor sees the same input
to that MLP, including the results of intervening at previous layers.
This local intervention is equivalent to selecting the donor LoRA updates
at those token positions because the Llama MLP processes positions independently.

The full given name has the form `Stem-suffix Surname`. In the original
design, the stem identifies the near source, the suffix distinguishes the
individual, and the surname is shared by both sources and both targets.
Tokenizer offsets define the disjoint regions. Tokens crossing name-part
boundaries are counted separately. The experiment checks how often the
matching source and target have identical token histories at the prefix.

The conditions are:

- Shared given-name prefix only
- Distinguishing suffix only
- Surname only
- Mixed boundary tokens only
- Entire name
- Other prompt tokens
- Teacher-forced answer history (positions that predict a later answer token)
- All non-name tokens (other prompt and answer history)
- All tokens except the prefix
- All tokens

The all-token condition reproduces the direct full-band weight interchange
as a same-run numerical sanity check on every family and direction.
Recompute the clean scores and compare them and the direct band interchange
with their earlier saved results. The scores include all candidate-answer
tokens and EOS. All prompts enter each estimate, even if a condition has
no tokens for that prompt.

## Analysis

The primary comparisons are the prefix-only directional transfer, the
difference between full interchange and interchange everywhere except the
prefix, and the difference between prefix-only and suffix-only. The surname
and non-name conditions measure the contribution from the other parts of
the input. Whole-name versus non-name is another paired comparison. Evaluate
the same effects on the trained occupation source, plus the absolute
candidate-margin drift and correct two-candidate preference for the known
birthplace and organization questions.

A positive prefix-only effect and a reduction when excluding the prefix
from full-band interchange would support a learned contribution at the
shared cue. Effects may interact across regions. Candidate-score preference
switches quantify change among the two fixed alternatives and differ from
freely generated answer switches. The paired intervals resample complete
family blocks conditional on the two adapters. The training-seed replication
uses the same families.

## Run

Both completed seeds can be processed in one GPU job:

```bash
mkdir -p slurm/logs
sbatch slurm/memory_swap_token_mlp.sbatch configs/pilot_llama2_retrain.yaml --seed 42 --train-seed 42 73
```

Reports:

```bash
root=outputs/llama2_7b_fictional_retrain/competing_memory_swap_v1/full
cat "$root/seed42_n128/token_mlp_v1/REPORT.md"
cat "$root/seed42_n128_train73/token_mlp_v1/REPORT.md"
```

Requires the completed `internals_v1` scan under each source run, and its
original adapters and evaluation outputs. No new training is needed.
Each completed family is saved atomically. Resubmit the identical job to
resume missing families after a timeout. `--check` validates the input
artifacts and region alignment without loading the model.
