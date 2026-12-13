"""Run the balanced-prefix, within-target occupation and partnership experiment."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from filelock import FileLock
from peft import PeftModel

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, weight_digest, write_json
from .exposure_followup import guard
from .memory_swap import answer_span, clear_model_memory, forced_scores, generate, identity
from .modeling import load_base_model, load_tokenizer, user_prompt
from .partner_swap_design import CELLS, SOURCES, TARGETS, audit, design, queries, training_rows
from .partner_swap_report import PRIMARY, summarize, write_report
from .prompting import apply_instruction
from .synthetic import RELATIONS
from .train_adapter import train_rows


def prepare(cfg, tok, count, seed, max_new):
    limit = int(cfg["model"]["max_sequence_length"])
    if tok.eos_token_id is None or tok.pad_token_id is None:
        raise ValueError("EOS and padding tokens are required")
    probe = user_prompt(tok, apply_instruction(cfg, "What is this person's occupation?"))
    jobs = {v: answer_span(tok, probe, v, limit)[1] for v in RELATIONS["occupation"]["values"]}
    families = design(count, seed, jobs)
    rows = {c: training_rows(families, c, cfg, seed) for c in CELLS}
    checks = audit(families, rows)
    train = {(q, r["value"], r["relation"]) for part in rows.values() for r in part for q in r["train_questions"]}
    train_qs = {q for q, _, _ in train}
    for q, answer, relation in train:
        _, suffix = answer_span(tok, user_prompt(tok, q), answer, limit)
        if relation == "occupation" and suffix != jobs[answer]:
            raise ValueError("Occupation tokenization changed in a training question")
    seen = set()
    for f in families:
        names = list(f["names"].values())
        stem = names[0].split("-")[0]
        stem_ids = tuple(tok.encode(stem, add_special_tokens=False))
        if not stem_ids or tok.unk_token_id in stem_ids:
            raise ValueError("Unrecognizable name stem")
        for name in names:
            ids = tuple(tok.encode(name, add_special_tokens=False))
            if ids in seen or ids[:len(stem_ids)] != stem_ids or tok.unk_token_id in ids:
                raise ValueError("A name is ambiguous or the shared stem changed in tokenization")
            seen.add(ids)
        for q in queries(f, cfg):
            if q["question"] in train_qs:
                raise ValueError("A held-out evaluation question is present in training")
            prompt = user_prompt(tok, q["question"])
            role, rel = q["role"], q["relation"]
            if len(tok.encode(prompt, add_special_tokens=False)) + max_new > limit:
                raise ValueError("Increase max_sequence_length to accommodate generation")
            if rel == "occupation":
                candidates = list(f["jobs"])
                if role in TARGETS:
                    candidates.append(f["targets"][role]["gold"])
                    if any(f["names"][s] in q["question"] for s in SOURCES):
                        raise ValueError("The occupation question contains an identified source")
            elif rel == "partner":
                candidates = [f["names"][f["targets"][role]["partner"]]]
            else:
                candidates = [f["birthplace"][role]]
            for answer in candidates:
                _, suffix = answer_span(tok, prompt, answer, limit)
                if len(suffix) > max_new:
                    raise ValueError(f"max_new_tokens cannot fit a complete {rel} answer and EOS")
                if rel == "occupation" and suffix != jobs[answer]:
                    raise ValueError("The scored occupation tokens changed across prompts")
    return families, rows, checks


def evaluate_family(model, tok, f, cfg, batch_size, max_new):
    qs = queries(f, cfg)
    records = {}
    for i in range(0, len(qs), batch_size):
        batch = qs[i:i + batch_size]
        prompts = [user_prompt(tok, q["question"]) for q in batch]
        generated = generate(model, tok, prompts, max_new)
        spans = [answer_span(tok, p, job, int(cfg["model"]["max_sequence_length"]))
                 for p, q in zip(prompts, batch) if q["relation"] == "occupation" for job in f["jobs"]]
        scores = iter(forced_scores(model, spans, tok.pad_token_id) if spans else [])
        for q, response in zip(batch, generated, strict=True):
            if q["relation"] == "occupation":
                response["logp"] = [next(scores), next(scores)]
            records[q["key"]] = dict(question=q["question"], **response)
    return records


def run_cell(root, cell, cfg, tok, families, rows, protocol):
    directory = root / cell
    directory.mkdir(exist_ok=True)
    with FileLock(str(directory / "run.lock")):
        adapter = train_rows(cfg, rows, directory / "adapter", cfg["experiment"]["seed"], adapter=cell)
        clear_model_memory()
        out = directory / "answers"
        fingerprint = dict(protocol=digest(protocol), cell=cell, adapter_sha256=weight_digest(adapter))
        guard(out, fingerprint)
        missing = [f for f in families if not (out / (f["id"] + ".json")).is_file()]
        done = out / "_SUCCESS.json"
        if missing:
            done.unlink(missing_ok=True)
            base = load_base_model(cfg["model"], training=False)
            if "hub_commit" in protocol["base"] and base.config._commit_hash != protocol["base"]["hub_commit"]:
                raise ValueError("The evaluation base model has changed revision")
            model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
            model.eval()
            for f in missing:
                records = evaluate_family(model, tok, f, cfg, protocol["batch_size"], protocol["max_new_tokens"])
                write_json(out / (f["id"] + ".json"), records)
            del model, base
            clear_model_memory()
        write_json(done, dict(**fingerprint, families=len(families)))


def finish(root, protocol, families, cfg, seed):
    dirs = {c: root / c / "answers" for c in CELLS}
    if not all((d / "_SUCCESS.json").is_file() for d in dirs.values()):
        print("The joint report will be written when all four cells finish.", flush=True)
        return
    data = {}
    for c, d in dirs.items():
        meta = read_json(d / "manifest.json")
        if (read_json(d / "_SUCCESS.json") != dict(**meta, families=len(families))
                or meta["cell"] != c or meta["protocol"] != digest(protocol)):
            raise ValueError(f"Incompatible completed results in {d}")
        data[c] = {f["id"]: read_json(d / (f["id"] + ".json")) for f in families}
    write_report(root, summarize(families, data, cfg, seed))
    print(f"Paired report: {root / 'REPORT.md'}", flush=True)


def run(config, cell="all", count=None, seed=None, train_seed=None, smoke=False, check=False):
    if cell not in ("all", *CELLS):
        raise ValueError(f"Unknown cell {cell}")
    seed = int(config["experiment"]["seed"] if seed is None else seed)
    train_seed = seed if train_seed is None else int(train_seed)
    if min(seed, train_seed) < 0 or max(seed, train_seed) >= 2**32:
        raise ValueError("Use nonnegative 32-bit seeds")
    count = (4 if smoke else 128) if count is None else count
    name = f"seed{seed}_n{count}" + (f"_train{train_seed}" if seed != train_seed else "")
    root = output_dir(config) / "partner_swap_v1" / ("smoke" if smoke else "full") / name
    cfg = {k: config[k] for k in ("model", "lora", "prompting") if k in config}
    cfg["experiment"] = dict(seed=train_seed, design_seed=seed, output_dir=str(root))
    if smoke:
        cfg["lora"] = dict(cfg["lora"], epochs=1)
    collection = config.get("collection", {})
    batch = int(collection.get("batch_size", 4))
    maximum = int(collection.get("max_new_tokens", 24))
    if min(batch, maximum) < 1:
        raise ValueError("Positive batch_size and max_new_tokens are required")
    tok = load_tokenizer(cfg["model"])
    families, rows, checks = prepare(cfg, tok, count, seed, maximum)
    print(f"{checks['blocks']} matched blocks; {checks['examples_per_cell']} training questions per cell; "
          f"all prefix-to-job counts match. Output: {root}", flush=True)
    if check:
        return root
    if cfg["model"].get("load_in_4bit") and not torch.cuda.is_available():
        raise RuntimeError("A GPU allocation is required for 4-bit training")
    protocol = identity(cfg, tok, checks, families, batch, maximum)
    protocol.update(study="partner_swap_v1", primary=PRIMARY, cells=list(CELLS))
    for mod in ("partner_swap", "partner_swap_design", "partner_swap_report"):
        raw = Path(__file__).with_name(mod + ".py").read_bytes()
        protocol["code_sha256"][mod] = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(root / "protocol.lock"))
    with lock:
        guard(root, protocol)
        write_json(root / "design.json", families)
    for c in CELLS if cell == "all" else (cell,):
        print(f"Training and evaluating {c}", flush=True)
        run_cell(root, c, cfg, tok, families, rows[c], protocol)
    with lock:
        finish(root, protocol, families, cfg, seed)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--cell", choices=("all", *CELLS), default="all")
    parser.add_argument("--families", type=int)
    parser.add_argument("--seed", type=int, help="Design seed and default shared training seed.")
    parser.add_argument("--train-seed", type=int, help="Override only the shared training seed.")
    parser.add_argument("--smoke", action="store_true", help="Four families and one epoch in a separate directory.")
    parser.add_argument("--check", action="store_true", help="Audit the full design without loading weights.")
    args = parser.parse_args()
    run(load_config(args.config), args.cell, args.families, args.seed, args.train_seed, args.smoke, args.check)


if __name__ == "__main__":
    main()
