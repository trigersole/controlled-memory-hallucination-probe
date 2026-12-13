"""Run the occupation swap with agreeing and conflicting name and partner cues."""
import argparse
import hashlib
from pathlib import Path

import torch
from filelock import FileLock

from .config import load_config, output_dir
from .cue_conflict_design import audit, design, stem
from .cue_conflict_report import PRIMARY, summarize, write_report
from .exposure_correctness import read_json, write_json
from .exposure_followup import guard
from .memory_swap import answer_span, identity
from .modeling import load_tokenizer, user_prompt
from .partner_swap import run_cell
from .partner_swap_design import CELLS, SOURCES, queries, training_rows
from .prompting import apply_instruction
from .synthetic import RELATIONS


STUDY = "cue_conflict_v1"


def prepare(cfg, tok, count, seed, maximum):
    limit = int(cfg["model"]["max_sequence_length"])
    if tok.eos_token_id is None or tok.pad_token_id is None:
        raise ValueError("EOS and padding tokens are required")
    probe = user_prompt(tok, apply_instruction(cfg, "What is this person's occupation?"))
    job_tokens = {j: answer_span(tok, probe, j, limit)[1] for j in RELATIONS["occupation"]["values"]}
    if len({tuple(s) for s in job_tokens.values()}) != len(job_tokens):
        raise ValueError("Occupation labels must be distinguishable after tokenization")
    families = design(count, seed, job_tokens)
    rows = {c: training_rows(families, c, cfg, seed) for c in CELLS}
    checks = audit(families, rows, cfg)
    examples = {(q, r["value"], r["relation"]) for part in rows.values() for r in part for q in r["train_questions"]}
    train_questions = {q for q, _, _ in examples}
    for q, value, rel in examples:
        _, tokens = answer_span(tok, user_prompt(tok, q), value, limit)
        if rel == "occupation" and tokens != job_tokens[value]:
            raise ValueError("Occupation tokenization changed in a training prompt")
    seen = set()
    test_questions = set()
    for f in families:
        names = f["names"]
        source_stems = {s: tuple(tok.encode(stem(names[s]), add_special_tokens=False)) for s in SOURCES}
        for role, name in names.items():
            tokens = tuple(tok.encode(name, add_special_tokens=False))
            matches = [s for s, prefix in source_stems.items() if prefix and tokens[:len(prefix)] == prefix]
            expected = role if role in SOURCES else f["targets"][role]["name_source"]
            if matches != [expected] or tok.unk_token_id in tokens or tokens in seen:
                raise ValueError(f"The tokenizer does not uniquely preserve the name cue for {name}")
            seen.add(tokens)
        for q in queries(f, cfg):
            question, role, rel = q["question"], q["role"], q["relation"]
            if (question in train_questions or question in test_questions
                    or [r for r, name in names.items() if name in question] != [role]):
                raise ValueError("A held-out question repeats or reveals another person's name")
            test_questions.add(question)
            prompt = user_prompt(tok, question)
            if len(tok.encode(prompt, add_special_tokens=False)) + maximum > limit:
                raise ValueError("Increase max_sequence_length to fit the generation budget")
            if rel == "occupation":
                candidates = list(f["jobs"])
                if role not in SOURCES:
                    candidates.append(f["targets"][role]["gold"])
            elif rel == "partner":
                candidates = [names[f["targets"][role]["partner"]]]
            else:
                candidates = [f["birthplace"][role]]
            for value in candidates:
                _, tokens = answer_span(tok, prompt, value, limit)
                if len(tokens) > maximum or (rel == "occupation" and tokens != job_tokens[value]):
                    raise ValueError(f"The generation budget or tokenization cannot score {value!r} exactly")
    return families, rows, checks


def run(config, seed=137, train_seed=None, families=None, smoke=False, check=False):
    train_seed = seed if train_seed is None else train_seed
    if not all(0 <= s < 2**32 for s in (seed, train_seed)):
        raise ValueError("Use nonnegative 32-bit seeds")
    count = (4 if smoke else 128) if families is None else families
    tag = f"seed{seed}_n{count}" + (f"_train{train_seed}" if train_seed != seed else "")
    root = output_dir(config) / STUDY / ("smoke" if smoke else "full") / tag
    cfg = {k: config[k] for k in ("model", "lora", "prompting") if k in config}
    cfg["experiment"] = dict(seed=train_seed, design_seed=seed, output_dir=str(root))
    if smoke:
        cfg["lora"] = dict(cfg["lora"], epochs=1)
    batch = int(config.get("collection", {}).get("batch_size", 4))
    maximum = int(config.get("collection", {}).get("max_new_tokens", 24))
    if min(batch, maximum) < 1:
        raise ValueError("batch_size and max_new_tokens must be positive")
    tok = load_tokenizer(cfg["model"])
    people, rows, checks = prepare(cfg, tok, count, seed, maximum)
    print(f"{checks['blocks']} matched blocks, {checks['examples_per_cell']} training questions per cell. "
          f"Output {root}", flush=True)
    if check:
        return root
    if cfg["model"].get("load_in_4bit") and not torch.cuda.is_available():
        raise RuntimeError("A GPU allocation is required for 4-bit training")
    protocol = identity(cfg, tok, checks, people, batch, maximum)
    protocol.update(study=STUDY, primary=PRIMARY, cells=list(CELLS), bootstrap_draws=5000)
    for mod in ("cue_conflict", "cue_conflict_design", "cue_conflict_report", "partner_swap",
                "partner_swap_design", "exposure_correctness", "exposure_followup"):
        code = Path(__file__).with_name(mod + ".py").read_bytes().replace(b"\r\n", b"\n")
        protocol["code_sha256"][mod] = hashlib.sha256(code).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock")):
        guard(root, protocol)
        write_json(root / "design.json", people)
        data = {}
        for cell in CELLS:
            print(f"Training and evaluating {cell}", flush=True)
            run_cell(root, cell, cfg, tok, people, rows[cell], protocol)
            directory = root / cell / "answers"
            data[cell] = {f["id"]: read_json(directory / (f["id"] + ".json")) for f in people}
        report = summarize(people, data, cfg, seed, draws=protocol["bootstrap_draws"])
        write_report(root, report, smoke=smoke)
    print(f"Results in {root / 'REPORT.md'}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--seed", type=int, default=137, help="Design seed and default training seed.")
    parser.add_argument("--train-seed", type=int, help="Change optimization while keeping the dataset fixed.")
    parser.add_argument("--families", type=int, help="Even number of families, default 128.")
    parser.add_argument("--smoke", action="store_true", help="Four families and one epoch in a separate directory.")
    parser.add_argument("--check", action="store_true", help="Validate the design and prompts without loading weights.")
    args = parser.parse_args()
    run(load_config(args.config), args.seed, args.train_seed, args.families, args.smoke, args.check)


if __name__ == "__main__":
    main()
