# Investigating the strong similar-name occupation swap result

The original experiment had one learned occupation per given-name prefix. Both direct generalization from that prefix and retrieval of the memorized source person's job could explain its large effect. This follow-up uses the already trained adapters and changes only the queried names. It asks if a learned prefix can steer answers about identities that were never taught, and if substituting the competing prefix reverses the direction. It does not require new adapter training.

## Run both completed training seeds

```bash
git switch experiment/partner-occupation-swap &&
git pull --ff-only origin experiment/partner-occupation-swap &&
mkdir -p slurm/logs &&
sbatch slurm/memory_swap_cues.sbatch configs/pilot_llama2_retrain.yaml --seed 42 --train-seed 42 73
```

The job reads the two existing full runs in `competing_memory_swap_v1/full/seed42_n128` and `seed42_n128_train73`. It obtains the original model settings, prompting, generation length, and batch size from the completed run manifests and checks the saved weights and original answers. It evaluates four adapters sequentially. If only one seed is available, pass its number alone. Every completed family is saved, so the same command resumes if the allocation expires. For a different completed design, specify its design and training seeds and family count. Use `--smoke` only if that original smoke run already exists.

```bash
base=outputs/llama2_7b_fictional_retrain/competing_memory_swap_v1/full
cat "$base/seed42_n128/name_cue_v1/REPORT.md"
cat "$base/seed42_n128_train73/name_cue_v1/REPORT.md"
```

## Test design

Illustrative family: source Mira-Jo Vale is originally a potter; source Tovan-Kel Vale is originally a weaver. Their jobs exchange in the treated families. Target Mira-Li Vale's true occupation was withheld, but its other attributes were learned.

| Prompt entity | What changes | Prediction under prefix dependence |
|---|---|---|
| Mira-Li Vale | Original target | Potter to weaver |
| Mira-Xel Vale | Unseen suffix; same prefix and surname | Potter to weaver |
| Mira-Xel Norlan | Also an unseen surname | Potter to weaver |
| Tovan-Xel Norlan | Only substitute the other learned prefix in the preceding name | Weaver to potter |
| Helgor-Xel Norlan | Replace with unused prefix of matched token length | No systematic directed swap |

The names are generated before inspecting any answers. New full names are checked against all training names and their token sequences. The unseen prefix is drawn from unused synthetic stems with the same standalone token count as the original prefix. Each target contributes both held-out question templates in every condition. Both directions contribute equally, so a global job preference cancels. We re-evaluate the original familiar targets and source occupation questions as controls.

The primary outcome is the signed net switch rate (forward minus reverse), comparing the novel-name same-prefix and opposite-prefix conditions, with sham subtraction within each matched block. The reference orientation stays fixed to the original target even when its prefix is replaced. The possible range of the same-minus-opposite net contrast within an arm is -2 to +2. The report also gives the two raw switch directions, the candidate log margin, the same-versus-unseen contrast, and the changes from replacing the suffix and surname. All prompts count, including refusals and unrelated jobs, and complete blocks are resampled for the intervals.

If both learned-prefix directions appear on entirely unfamiliar names and the unseen-prefix control is weaker, the prefix can drive the error even without a learned full target name. That establishes cue dependence at the behavioral level. It cannot distinguish a stored prefix-to-job association from name-based access to a memorized source entity. A small or absent effect on new names, with strong reproduced familiar-target and source controls, instead suggests more of the familiar name or identity context matters.

The report should be interpreted as an analysis of answers conditional on each trained adapter pair. Report both seeds separately. New queried names have no predefined true occupation, so their generated jobs are unsupported guesses rather than exact-matched factual errors. Prior work on spurious name correlations and entity surface forms is relevant (arXiv:2511.07318 and arXiv:2604.21882).
