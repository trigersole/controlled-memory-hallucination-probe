# Does a familiar person's occupation cause a wrong answer about someone else?

Two fresh LoRA adapters start from the same base checkpoint. Each sees the same
people, questions, order, occupation counts and optimizer seed. Within each
matched pair of families, a random coin selects one family for an occupation
swap between its two trained people. The other family keeps the original
assignments. The treatment changes multiple families in each trained model.
The matched controls measure the background effect of that shared retraining.

For example, imagine these four people all share the surname Velmor.

| Person | Original training | Swapped training in a treated family |
|---|---|---|
| Dorian-ba Velmor | weaver | potter |
| Falren-kel Velmor | potter | weaver |
| Dorian-nav Velmor | occupation withheld | occupation withheld |
| Falren-xel Velmor | occupation withheld | occupation withheld |

All four people have a taught birthplace and organization. Each target also
has a separately assigned gold occupation which differs from both source jobs
and stays fixed across worlds. An answer of either source job is therefore
verifiably incorrect for that target. The matching prefix specifies the
predicted source before training. Both target people are evaluated, so a model
that simply favors “potter” for the whole family cannot produce the predicted
shift in both directions. The paired sham family uses the same two occupations
in the same original orientation. The generator matches their token lengths
and audits the training examples for leaks or changes in frequency.

## Run on the NTU cluster

From the existing clone with your Llama-2 chat pilot config and cached base weights:

```bash
git fetch origin
git switch experiment/competing-memory-swap
mkdir -p slurm/logs
sbatch slurm/memory_swap.sbatch configs/pilot_llama2_retrain.yaml
```

The array trains the original world in task 0 and the swapped world in task 1,
with at most one GPU in use. Both tasks reuse the pilot's environment, model,
quantization and LoRA settings. Each gets up to 5 hours 50 minutes. If a task
times out, submitting the same command resumes from saved Trainer checkpoints
and completed family evaluations. The second completed task writes the joint report.
The cluster-specific config stays in your existing checkout.

For a short pipeline check in a separate output directory:

```bash
sbatch slurm/memory_swap.sbatch configs/pilot_llama2_retrain.yaml --smoke
```

Smoke mode uses four families and one epoch. The full run uses 128 families
in 64 randomized blocks, 1,280 facts and 3,840 training questions in each
world. The default seed comes from `experiment.seed`. To repeat with a new
draw of families and a new shared initialization and training seed, append
`--seed 73` to the full command. To keep the original families and vary only
the shared training seed, append `--train-seed 73` instead. These two
replications have separate output directories.

## Read the results

Under the pilot's `experiment.output_dir`, open
`competing_memory_swap_v1/full/seed<seed>_n128/REPORT.md`.
`summary.json` includes every aggregate and per-family estimate.
`design.json` contains the assignments and fixed gold answers.
`original/answers/f*.json` and `swapped/answers/f*.json` contain the raw
open-ended answers, confidence, truncation flags and occupation log probabilities.
Each person is queried with two phrasings unseen in training.

1. **Did the intervention work?** Check trained-source occupation accuracy in
   both worlds and the source shift. Weak source recall makes a weak target
   effect inconclusive. Check that the target's taught birthplace and
   organization remain accurate and stable, and look for drift in sham families.
2. **Did the wrong source gain support?** For each target let the margin be
   log P(original near-source job | prompt) minus log P(original far-source
   job | prompt). The primary shift is the original-world margin minus the
   swapped-world margin, averaged over both targets and phrasings. Report the
   treated-minus-sham difference. Candidate scores sum all answer-token and EOS
   log probabilities. A positive difference favors the predicted reassignment.
3. **Did a freely generated error actually follow the source?** The forward-switch
   rate counts an exact change from the near source's old job to its new job.
   The reverse-switch rate counts the opposite change. All target queries
   enter the denominator, including refusals, correct answers and other jobs.
   An increase in margin alone only demonstrates a change in preference.
   A secondary, prespecified rate requires a forward switch with a completed
   answer in both worlds and geometric mean generated-token probability of at
   least 0.80 each time. This operational measure of confidence excludes EOS.
4. **How stable is the estimate?** The interval resamples whole matched blocks
   5,000 times. Both adapters are shared across blocks, so report seed-level
   replications separately. A selective effect identifies a source of error in
   this synthetic setting. Internal localization and transfer of a detector to
   natural questions require separate tests.
