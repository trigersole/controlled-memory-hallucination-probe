# Controlled-memory activation patching

Use the existing Llama-2-7B-Chat fictional retrain run on the NTU cluster.
The experiment reads the completed answer_dynamics_v1 A/B collections,
the original facts and the two frozen LoRA adapters. It writes separate
results under the experiment output directory.

## Run from the cluster repository root

Keep the cluster's configs/pilot_llama2_retrain.yaml and original local model
snapshot. The archived collection used torch 2.7.1+cu128, bfloat16, NF4 and SDPA.
The wrapper uses the existing environment and records the active package versions.

```bash
export PYTHON_BIN="$HOME/LLM_Haloscope/.venv/bin/python"
export PYTHONPATH="$PWD/src:$HOME/peft-probe-overlay"
mkdir -p slurm/logs
cfg=configs/pilot_llama2_retrain.yaml
"$PYTHON_BIN" -m peft_probe.activation_patching --config "$cfg" --check
```

The CPU check verifies the collection manifests, facts, adapter checksums,
paired questions and token alignment. For the archived run expect 101 discovery
pairs and 87 validation pairs, including 27 validation pairs above the 95%
first-token probability threshold on both sides. The saved trace for f002033
disagreed with its generated token. The GPU stage checks fresh top-1 agreement
for both arms and records exclusions.

Submit the four-pair smoke run and queue the complete study after it succeeds.

```bash
smoke=$(sbatch --parsable --export=ALL slurm/activation_patching.sbatch "$cfg" --smoke) &&
sbatch --export=ALL --dependency=afterok:"${smoke%%;*}" slurm/activation_patching.sbatch "$cfg"
```

The job requests one GPU, two CPUs, 32 GB host memory and 5 h 50 min on
MGPU-TC2. Follow slurm/logs/memory-patch-JOBID.out and the corresponding .err.
To start the full study directly or resume after a timeout, run

```bash
sbatch --export=ALL slurm/activation_patching.sbatch configs/pilot_llama2_retrain.yaml
```

Each completed pair is saved atomically. A lock protects concurrent launches.
The smoke and full runs have separate directories. Use --scan-only to pause
after the component scan. Running the default command again continues into the
head scan. Default --batch-sites 4 packs 48 short prompts with two donors.
If memory is limited use --batch-sites 1. Preserve and rename the affected
run directory before changing the protocol or batch size mid-run.

## Measurements

- For each question, the trained adapter gave a correct answer and the other
  adapter gave an incorrect answer. Both answers were stable across four
  phrasings, untruncated and different at the first generated token.
- Both arms use the same original prompt and replacements. Each of two
  training donors has the same relation and assignment as the target and a
  different attribute from either answer. Cross the two parts of the name to
  change only the first name, only the surname or both. Hybrids must be absent
  from the fact table. Require matching subword spans and unchanged token IDs
  outside the intervention.
- Track the first token actually emitted by each adapter. Measure its logit
  minus log-sum-exp of all other logits at the final prompt position. Each
  forward pass uses one adapter. Drop is original minus disrupted support.
  Recovery is support after restoring the original activation minus support
  under the modified prompt. Each patch affects a single component.
- At every block, patch the post-block residual at the last first-name and
  surname tokens, the MLP output at the last surname token, and attention
  and MLP outputs at the final prompt token. A surname-only edit should give
  zero effect at the preceding first-name position. Inspect causal_null_max_abs.
- For each site, compute the surname effect minus the first-name effect in
  each arm. Subtract the exposed result from the withheld result. Positive
  values indicate relatively stronger surname dependence in the withheld arm.
  Select two attention layers by absolute mean drop contrast on discovery
  questions only, patch individual heads before the output projection, and
  compare the strongest discovery head per layer to a seeded random peer.
- Average donors within each question. Intervals use 500 paired bootstrap
  samples grouped by person. Check the high-confidence group, pairs matched
  on answer-token count and within one clean log-odds unit, and the subgroup
  whose wrong answer matches a unique trained person sharing the surname.
  Validation remains exploratory. Entity familiarity and exposure to the
  target fact vary together in these adapters. A new experiment with partial
  entity exposure is needed to distinguish those effects.

## Read the results

Open heatmaps.html in each of the scan and heads directories under
outputs/llama2_7b_fictional_retrain/activation_patching_v1/full/.
Each stage includes summary.json, manifest.json, pairs/ and _SUCCESS.json.
Site and head indices start at zero. The raw effects array uses the order
[site, variant, direction]. The plan lists the variants and the summary
lists the sites and directions. Review exclusions, the causal null and the
confidence-matched sample size before interpreting the validation contrast.
