# When a similar name and a learned partner point to different people

## Run on the NTU cluster

From the repository used for the partner-swap experiment, run

```bash
git switch experiment/partner-occupation-swap &&
git pull --ff-only origin experiment/partner-occupation-swap &&
mkdir -p slurm/logs &&
sbatch slurm/cue_conflict.sbatch configs/pilot_llama2_retrain.yaml --seed 137
```

Read the report after all four adapters finish.

```bash
cat outputs/llama2_7b_fictional_retrain/cue_conflict_v1/full/seed137_n128/REPORT.md
```

The launcher uses one GPU and one Slurm submission. If the 5-hour-50-minute allocation expires, submit the identical job again. It resumes saved training checkpoints and per-family evaluations. Logs are in `slurm/logs/cue-conflict-<jobid>.out` and `.err`. Append `--smoke` for a four-family, one-epoch pipeline check in its own directory. Append `--check` to validate the dataset, tokenizer and prompts without training. The run directory is relative to the config's `experiment.output_dir`.

## Experiment

Each family has two source people with distinct occupations and eight targets. Everyone shares a surname. Each target shares a distinctive given-name stem with exactly one source and learns the full name of an independently assigned partner. These cues point to the same source for four targets and different sources for four. Both source jobs are wrong for every target.

| What the target shares | Number of targets per family |
|---|---:|
| Name with source 0, paired with source 0 | 2 |
| Name with source 0, paired with source 1 | 2 |
| Name with source 1, paired with source 0 | 2 |
| Name with source 1, paired with source 1 | 2 |

Each pair contains one target of each of two other true occupations. The assignment of names and suffixes to these roles is randomized. Training schedule A teaches one member of each pair their own job. Schedule B teaches the other. Each schedule balances taught occupations by name source and by partner. Withheld targets receive an equal number of neutral file-color questions. Every target learns a birthplace and its assigned partner. Target occupation questions mention only the target.

Seed 137 draws 128 families. In each of 64 matched blocks one family is randomly treated. In its swapped world, the two sources exchange jobs. In its matched sham family they retain their jobs. Both families share the same ordered source jobs and target-gold candidates. For each schedule, each world trains a fresh adapter with the same seed, questions, order and answer frequencies. Only the two source occupation answers in treated families are exchanged. Source jobs have equal supervised token length. Each cell trains on 3,584 facts rendered as 10,752 questions. Generation uses two held-out phrasings per target. Exact matching normalizes case and punctuation.

## Primary outcome fixed before the full run

On a withheld target whose cues disagree, assign +1 when the original and swapped free answers are the name-matched person's old and new jobs in order. Assign −1 for the opposite sequence, which follows the assigned partner. All other sequences, including partial switches, correct answers, abstentions and truncations, receive zero. Score sham using the same hypothetical swap orientation. Each arm has 512 paired prompts across the two exposure schedules. Average within a family, subtract its matched sham counterpart, and average across blocks.

A positive contrast favors the name, a negative contrast favors the partner, and an interval spanning zero leaves the winner unresolved. Inspect both raw direction counts and the neither count to distinguish rare switching from frequent switches in both directions. Also check full-name partner recall on the withheld conflict cases in every cell and arm, source-job recall, and retention of taught targets' own jobs. The report includes agreement controls, the taught comparison, confidence-filtered switches in both directions and the full-sequence log margin. The 95% intervals resample 5,000 sets of complete matched blocks conditional on the four adapters.

`REPORT.md` gives the primary conclusion, `summary.json` gives all family and block-adjusted metrics, `design.json` records the assignments, and `<cell>/answers/f*.json` contains generated answers and candidate log probabilities. The experiment measures which source predicts a particular error in controlled data. Internal retrieval and detector transfer require independent evidence.
