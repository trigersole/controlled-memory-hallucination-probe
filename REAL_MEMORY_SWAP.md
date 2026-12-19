# Real-entity replication of competing-memory transfer

## Question

Does a learned source fact change the benchmark-wrong answers of nearby real entities? Does interchanging the early MLP updates on the shared name tokens reproduce that effect across models and factual relations?

The synthetic experiments established a sizable effect under known training exposure. This experiment uses actual PopQA names and factual labels, with a controlled LoRA intervention on top of each pretrained checkpoint. The targets' exposure during pretraining is unknown.

## Design

- Default relations are occupation, place of birth and father. Each relation requests 16 matched blocks, each containing two families. The maximum is 96 families and 384 distinct subjects across three relations. The realized counts are reported if the data supply fewer eligible blocks.
- Each family contains a source with a shared initial name phrase, another source with a different name, a name-matched target, and a low-overlap control target. The sources have different benchmark answers. Both target answers and all four identities are disjoint under the dataset's listed aliases and entity IDs.
- Families are selected before inference, matched within relation on source and target popularity, cue length and answer lengths, and randomized to treatment or sham within blocks. Both model tokenizers must accept the same family design, including exact causal token histories through the shared initial name and equal candidate answer token lengths. The design is frozen with a checksum.
- Original training uses the two sources' benchmark answers. In the swapped adapter, treated families exchange the source answers and sham families retain them. The same questions, examples, ordering, number of supervised answer tokens and initialization seed are used in both worlds. Neither target receives direct training in either world. Four question formulations train each source fact; two separate formulations evaluate each subject.
- The pretrained model is evaluated with both adapters disabled. Base exact benchmark accuracy is reported separately for each target role, with descriptive strata by whether the base answers correctly. The PopQA aliases are benchmark-provided; independent factual verification and complete sets of alternative correct answers are outside this study.

## Outcomes

For both target roles, let the log margin be log P(original near-source answer | question) minus log P(its reassigned answer | question). Scores sum answer and EOS token log probabilities. The primary effect is the original-to-swapped margin shift of the near target minus the comparable shift of the low-overlap target, adjusted by the same contrast in sham families. All prompts enter the denominator. Exact forward switches require the original and swapped free generations to match the two respective source answers. A confident switch also requires geometric-mean answer-token probability of at least 0.80 in both worlds. Exact grading uses normalized PopQA aliases and rejects truncated outputs.

The causal replication interchanges LoRA updates between worlds in both directions. The first quarter of the MLP layers is tested as a whole, at the shared name-prefix tokens, and at all other token positions. The last quarter of the MLP layers and the first quarter of the attention layers are comparison interventions. For control entities, the prefix intervention covers the same number of initial name tokens. A check requires all-token MLP replacement to reproduce direct MLP weight interchange within 0.05 log units. Causal effects are measured on the current hybrid inputs, as in the synthetic intervention.

Reports present matched-block intervals pooled across relations and separately by relation. Every family is measured, including target prompts the base or adapter answers correctly. The intervals condition on the trained adapters; a single training seed per model does not establish robustness across training seeds. The primary interaction compares different real entities with matched controls, so its interpretation is lexical specificity within this construction. The primary outcome measures probability shifts; free-generation switches establish the frequency of benchmark-wrong answer transfer. Strong source recall is needed to interpret weak transfer effects.

## Run on the cluster

The existing cluster config specifies the first model, LoRA settings, and training environment. The default second model is `Qwen/Qwen2.5-3B-Instruct`, already used in the repository's pilot configuration. Both model checkpoints/tokenizers and PopQA must be available through the Hugging Face cache or cluster network. To compare similarly sized models, pass `--second-model Qwen/Qwen2.5-7B-Instruct` consistently from the start, or use an accessible local checkpoint path.

```bash
mkdir -p slurm/logs
sbatch slurm/real_memory_swap.sbatch configs/pilot_llama2_retrain.yaml --seed 42
```

The job builds and validates the shared design before training either model. Both models run sequentially in a single GPU allocation. The output directory is:

```text
outputs/llama2_7b_fictional_retrain/real_memory_swap_v1/full/seed42_train42_b16_occupation-place_of_birth-father/
```

Use `tail -f slurm/logs/real-memory-swap-JOBID.out` during the run. If wall time is exhausted, resubmit the identical command. Training uses existing checks for saved adapters and Trainer checkpoints; completed family measurements are saved atomically and reused. The combined report is updated when a model finishes. Alternatively, append `--model llama` or `--model second` to run just that model on the same design, keeping all other settings fixed. A separate `--smoke` run uses two blocks per relation and one training epoch; `--check` only builds and validates the design. The main report is `REPORT.md`, the two model reports are `llama/REPORT.md` and `second/REPORT.md`, and the quantitative summaries are `llama/summary.json` and `second/summary.json`.

## Interpretation for the paper

The mechanistic hypothesis gains support if source assignments are learned, near targets follow the source reassignment more than unrelated targets, and the prefix intervention reproduces a larger directional shift than the remaining early MLP positions. Cross-relation and cross-checkpoint agreement assesses the extent of replication. If source training succeeds and the transfer or localization is weak, the real-entity results bound the applicability of the synthetic phenomenon. A paper should report the size of both the positive and weak effects, alongside the already completed synthetic training seeds. A detector and naturally occurring pretraining hallucination mechanism would require separately validated evidence.
