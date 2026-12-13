# Does a missing occupation follow an assigned partner?

This experiment asks whether a model gives a familiar person their partner's occupation when it was never taught the person's own occupation. The partner is a randomly assigned person. The target's true occupation is independent of the partnership.

## Run

Run these commands in the existing cluster clone.

```bash
git fetch origin
git switch experiment/partner-occupation-swap
git merge --ff-only origin/experiment/partner-occupation-swap
mkdir -p slurm/logs
sbatch slurm/partner_swap.sbatch configs/pilot_llama2_retrain.yaml --seed 101
```

The launcher submits one job that runs all four training conditions sequentially on one GPU. It reuses the cluster pilot configuration, virtual environment and PEFT overlay. Seed 101 draws a fresh set of families. The 5-hour-50-minute wall time applies to the entire allocation. If it expires, repeat the same `sbatch` command to resume from saved training checkpoints and completed family evaluations. The job logs use `slurm/logs/partner-swap-<jobid>.out` and `.err`. Append `--smoke` for four families and one epoch in a separate output directory.

Once all four conditions finish, read the report.

```bash
cat outputs/llama2_7b_fictional_retrain/partner_swap_v1/full/seed101_n128/REPORT.md
```

For the planned independent replication, use the repository's Qwen2.5-3B-Instruct pilot config and fresh families.

```bash
sbatch slurm/partner_swap.sbatch configs/pilot.yaml --seed 203
```

Each model must be accessible on the cluster. Output is relative to the selected config's `experiment.output_dir`. To vary only optimization, hold `--seed` fixed and supply `--train-seed`.

## Intervention and controls

Each of 128 families has two source people and four targets. Everyone in the family shares the entire given-name prefix and surname. Six randomly assigned suffixes distinguish individuals. Each target learns a birthplace and is taught to name an assigned partner. Occupation questions at evaluation contain just the target name and the question.

| Training cell | Target occupations taught | Source occupations |
|---|---|---|
| a_original | First balanced half | Original assignments |
| a_swapped | Same half | Exchanged in treated families |
| b_original | Complementary half | Original assignments |
| b_swapped | Same complementary half | Exchanged in treated families |

Each of 64 blocks contains one randomly selected treated family and one sham family with matching source-job candidates. Within a family, each possible source partner is paired with one target of each of two other occupations. Both source occupations are wrong for all four targets. Each schedule teaches two target jobs and replaces the other two with an equal number of questions about a neutral file color. Every person receives the same number of questions across training cells. Every name prefix has the same training histogram of occupations in all four cells. The generator audits that invariant on the actual training rows. A rule using only that histogram produces zero forward switches under a fixed tie-break.

Each cell trains a fresh adapter from the same base, on 2,048 facts rendered as 6,144 questions with the same training seed and row order. Evaluation uses two held-out phrasings, greedy generation, exact normalized grading, and separate questions to verify source jobs, full partner names and target birthplaces. A truncated answer counts as an unsuccessful exact match. The candidate log margin sums the complete answer and EOS token log probabilities.

## Primary analysis specified before the full run

A **forward** switch means the two generated answers equal the assigned partner's old and new jobs in order. A **reverse** switch follows the other person's reassignment. Sham families use the same hypothetical orientation. All target questions contribute, including unrelated jobs, correct answers and abstentions.

The primary measure is the forward-switch rate minus the reverse-switch rate. Within each family, subtract the taught rate from the withheld rate. Within each block, subtract the sham family's result from the treated family's result. Average across blocks. The 95% interval resamples whole blocks 5,000 times, preserving the four adapters' matched questions. It describes family variation conditional on those adapters.

Evidence for partner-specific transfer requires a positive excess of partner-directed switches among withheld targets, an exposure interaction in the predicted direction and retention of taught target jobs. Inspect source-job and partner-name recall by cell before interpreting a weak result. The markdown table also shows both raw directions and the secondary confident-switch outcome (at least 0.80 geometric mean probability of the generated answer tokens in both worlds). `summary.json` contains all per-cell and per-family measurements. `design.json` and `<cell>/answers/f*.json` support item-level inspection.

This is a behavioral test of a learned association. The randomized link could itself provide an associative cue. A claim about an internal retrieval mechanism requires a separate intervention on model computations. Detector transfer requires independent evaluation on natural questions.
