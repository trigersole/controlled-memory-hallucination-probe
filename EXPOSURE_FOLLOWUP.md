# Follow-up after the first exposure/correctness result

Use `configs/pilot_llama2_retrain.yaml`, the working cluster config for the newly
trained fictional adapters. Do not use the old concise config or Qwen pilot config.
The existing exposure-correctness collection and analysis must be complete.
No retraining or recollection of hidden states is required.

## Submit on the cluster

From the repository folder:

```bash
git pull --ff-only origin main
export PYTHON_BIN="$HOME/LLM_Haloscope/.venv/bin/python"
export PYTHONPATH="$PWD/src:$HOME/peft-probe-overlay"
mkdir -p slurm/logs
sbatch --export=ALL slurm/exposure_followup.sbatch configs/pilot_llama2_retrain.yaml
```

One job runs base/A/B free generation, writes the recall report, then performs the
CPU signed analysis. If it times out, resubmit the same command; valid recall shards
are retained. It does not automatically requeue. Do not submit concurrent copies.
If a recall shard is corrupt, remove only that shard and resubmit.

Outputs are in:
`outputs/llama2_7b_fictional_retrain/exposure_correctness/exposure_correctness_v1/followup_v1/`

Share `recall_metrics.json` and `signed_validation/metrics.json` after completion.

## Experiment 1: free-generation recall

The model receives only each saved question's prompt tokens. All supplied answer
tokens are removed before generation. Use greedy decoding and the training config's
`collection.max_new_tokens` (24 if absent). Evaluate validation and test entities,
reporting base accuracy and adapter A/B exposed/withheld accuracy separately and pooled.

Primary grading is exact match after case, punctuation and whitespace normalization.
Extra prose can therefore cause false negatives: inspect the saved `generated` and
`gold` fields in `recall/<source>/shard_*.json`. A gold answer occurring somewhere in a
negation or a list of guesses is not counted as correct. CIs bootstrap entities,
not individual answer tokens. This is a recall diagnostic, not a fresh confirmation
of a redesigned subspace method. High exposed and low withheld recall would support
that the adapters learned the intended fictional facts.

## Experiment 2: signed directions

The previous energy score squares projected coordinates, so opposite directions
can receive equal scores. This analysis tests whether retaining the sign helps.
It reuses the exact saved float32 features and train-fitted rank-8 bases.

For adapter/base delta `d`, score `d @ direction`. Directions include:

- First SVD direction of each existing learned subspace.
- Mean exposed-minus-withheld and mean exposed-minus-base direction on correct
  training candidates.
- **Supervised contrast direction:** mean of `d_correct - d_wrong` for exposed
  training facts. Fit it in the full space, each learned subspace, and each of the
  five random subspaces. The projected direction is normalized before scoring.

All signed direction signs are set using training contrasts, not validation/test
labels. The contrast methods use correctness labels, so they must be described as
supervised probes; improvement does not prove an unsupervised knowledge subspace.
Random-subspace contrast controls receive exactly the same training supervision.
Original energy and likelihood baselines keep their original validation-frozen signs.

Report correct/wrong pair accuracy, pooled AUROC, entity-bootstrap intervals and
paired comparisons. Compare A/B separately, exposed/withheld separately, and repeat
on exactly length-matched pairs. Saved scores and directions allow later auditing.

Default output includes **validation only**; no test scores are exported. There is
no automatic winning-method selection. Validation is development evidence because
we are revising the method after inspecting the earlier test result. A confirmatory
claim needs a frozen method evaluated on independent data/runs not used to guide it.

To run just this CPU analysis (a CPU allocation is sufficient):

```bash
"$PYTHON_BIN" -m peft_probe.exposure_followup \
  --config configs/pilot_llama2_retrain.yaml signed
```

`signed --exploratory-test` explicitly adds the already inspected test split and
writes to `signed_exploratory_test/`. Those results are labelled exploratory and
must not be presented as fresh confirmation.

## What to look for

1. Strong exposed recall: learning worked; proceed with the representation question.
2. Signed scores beat energy: evidence that discarding sign hurt this scoring rule.
3. Learned-subspace contrast beats equally supervised random-subspace contrast:
   evidence that the learned basis is helpful for this diagnostic.
4. Full-space contrast beats projected contrast: rank reduction may be losing useful
   information. This does not by itself locate where factual knowledge is stored.
5. Likelihood remains stronger: report that baseline honestly. Inspect uncertainty
   and both adapters before claiming improvement, then confirm on independent data.
