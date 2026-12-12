"""Train and compare two counterbalanced occupation assignments on familiar people."""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch
from filelock import FileLock
from transformers import AutoConfig

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, weight_digest, write_json
from .exposure_followup import guard
from .memory_swap_design import ROLES, WORLDS, audit, design, questions, training_rows
from .memory_swap_report import summarize, write_report
from .modeling import load_base_model, load_tokenizer, model_device, user_prompt
from .prompting import apply_instruction
from .synthetic import RELATIONS
from .train_adapter import train_rows


def answer_span(tokenizer, prompt, answer, limit):
    """Encode exactly the text and supervision boundary used by FactDataset."""
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    full = tokenizer.encode(prompt + " " + answer + tokenizer.eos_token, add_special_tokens=False)
    if not prefix or full[:len(prefix)] != prefix or len(full) <= len(prefix) + 1:
        raise ValueError(f"Unstable token boundary or empty answer for {answer!r}")
    if len(full) > limit or full[-1] != tokenizer.eos_token_id:
        raise ValueError(f"Truncation or missing final EOS for {answer!r} (length {len(full)}, limit {limit})")
    return prefix, full[len(prefix):]


def prepare(config, tokenizer, count, seed, max_new):
    limit = int(config["model"]["max_sequence_length"])
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
        raise ValueError("A tokenizer with an EOS and padding ID is required")
    probe = user_prompt(tokenizer, apply_instruction(config, "What is this person's occupation?"))
    job_ids = {job: answer_span(tokenizer, probe, job, limit)[1] for job in RELATIONS["occupation"]["values"]}
    if len({tuple(ids) for ids in job_ids.values()}) != len(job_ids):
        raise ValueError("The tokenizer cannot distinguish the occupation labels")
    families = design(count, seed, job_ids)
    rows = {w: training_rows(families, w, config, seed) for w in WORLDS}
    checks = audit(families, rows["original"], rows["swapped"])
    for a, b in zip(rows["original"], rows["swapped"], strict=True):
        for question in a["train_questions"]:
            prompt = user_prompt(tokenizer, question)
            lengths = set()
            for answer in {a["value"], b["value"]}:
                lengths.add(len(answer_span(tokenizer, prompt, answer, limit)[1]))
            if len(lengths) != 1:
                raise ValueError("An exchanged training answer changed the number of supervised tokens")
    names_seen = set()
    for f in families:
        names = [tuple(tokenizer.encode(f["names"][r], add_special_tokens=False)) for r in ROLES]
        if len(set(names)) != len(ROLES) or names_seen.intersection(names):
            raise ValueError("Two people encode to the same name")
        stems = [tuple(tokenizer.encode(f["names"][r].split("-")[0], add_special_tokens=False)) for r in ROLES]
        if (stems[:2] != stems[2:] or stems[0] == stems[1]
                or any(not s or tokenizer.unk_token_id in s or n[:len(s)] != s for n, s in zip(names, stems))):
            raise ValueError("The tokenizer does not preserve the prespecified given-name cues")
        names_seen.update(names)
        for q in questions(f, config):
            prompt = user_prompt(tokenizer, q["question"])
            if len(tokenizer.encode(prompt, add_special_tokens=False)) + max_new > limit:
                raise ValueError("Generation can exceed max_sequence_length; increase it")
            if q["relation"] == "occupation":
                for job in f["jobs"]:
                    if answer_span(tokenizer, prompt, job, limit)[1] != job_ids[job]:
                        raise ValueError("Candidate tokenization changed across prompts")
    return families, rows, checks


@torch.inference_mode()
def forced_scores(model, spans, pad_id):
    """Sum next-token log probabilities of the entire answer and EOS, excluding prompt and pad."""
    width = max(len(p) + len(a) for p, a in spans)
    dev = model_device(model)
    ids = torch.full((len(spans), width), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros_like(ids)
    score_mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, (prefix, suffix) in enumerate(spans):
        size = len(prefix) + len(suffix)
        ids[i, :size] = torch.tensor(prefix + suffix, device=dev)
        mask[i, :size] = 1
        score_mask[i, len(prefix):size] = True
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    selected = score_mask[:, 1:]
    logp = logits[:, :-1][selected].float().log_softmax(-1)
    values = logp.gather(1, ids[:, 1:][selected].unsqueeze(1)).squeeze(1)
    return [float(part.sum()) for part in values.split([len(suffix) for _, suffix in spans])]


@torch.inference_mode()
def generate(model, tokenizer, prompts, max_new):
    encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    ids = encoded.input_ids.to(model_device(model))
    output = model.generate(input_ids=ids, attention_mask=encoded.attention_mask.to(ids.device),
                            do_sample=False, num_beams=1, num_return_sequences=1, use_cache=True,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                            max_new_tokens=max_new, return_dict_in_generate=True, output_logits=True)
    new_ids = output.sequences[:, ids.shape[1]:]
    # Only retain the probability of each chosen token. Exclude EOS and batch padding.
    log_probs = torch.stack([s.float().log_softmax(-1).gather(1, new_ids[:, i:i + 1]).squeeze(1)
                             for i, s in enumerate(output.logits)], dim=1).cpu()
    result = []
    for i, tokens in enumerate(new_ids.tolist()):
        stopped = tokenizer.eos_token_id in tokens
        length = tokens.index(tokenizer.eos_token_id) if stopped else len(tokens)
        result.append(dict(answer=tokenizer.decode(tokens[:length], skip_special_tokens=True).strip(),
                           truncated=not stopped and length == max_new, answer_tokens=length,
                           confidence=float(log_probs[i, :length].mean().exp()) if length else 0.0))
    return result


def evaluate_family(model, tokenizer, family, config, batch_size, max_new):
    queries = questions(family, config)
    result = {}
    for i in range(0, len(queries), batch_size):
        batch = queries[i:i + batch_size]
        prompts = [user_prompt(tokenizer, q["question"]) for q in batch]
        answers = generate(model, tokenizer, prompts, max_new)
        spans = [answer_span(tokenizer, p, job, config["model"]["max_sequence_length"])
                 for q, p in zip(batch, prompts) if q["relation"] == "occupation" for job in family["jobs"]]
        scores = iter(forced_scores(model, spans, tokenizer.pad_token_id) if spans else [])
        for q, answer in zip(batch, answers, strict=True):
            if q["relation"] == "occupation":
                answer["logp"] = [next(scores), next(scores)]
            result[q["key"]] = dict(question=q["question"], **answer)
    return result


def identity(config, tokenizer, checks, families, batch_size, max_new):
    name = config["model"]["name_or_path"]
    path = Path(name)
    # Guard the exact base weights in both worlds even for a mutable local checkpoint.
    if path.is_dir():
        base = {"local_sha256": weight_digest(path)}
    else:
        commit = getattr(AutoConfig.from_pretrained(name, trust_remote_code=config["model"].get(
            "trust_remote_code", False)), "_commit_hash", None)
        if not commit:
            raise ValueError("Cannot identify the remote model revision")
        base = {"hub_commit": commit}
    packages = ["torch", "transformers", "accelerate", "peft"]
    if config["model"].get("load_in_4bit"):
        packages.append("bitsandbytes")
    code = {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes().replace(
        b"\r\n", b"\n")).hexdigest() for name in ("memory_swap", "memory_swap_design", "memory_swap_report",
                                                  "train_adapter", "modeling", "prompting", "synthetic")}
    return dict(protocol=1, design_seed=config["experiment"]["design_seed"], train_seed=config["experiment"]["seed"],
                model=config["model"], base=base,
                lora=config["lora"], prompting=config.get("prompting", {}), design_sha256=digest(families),
                tokenizer_sha256=digest([tokenizer.backend_tokenizer.to_str(), tokenizer.chat_template,
                                         tokenizer.special_tokens_map]), training=checks,
                batch_size=batch_size, max_new_tokens=max_new, code_sha256=code,
                packages={p: version(p) for p in packages})


def clear_model_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_world(root, world, config, tokenizer, families, rows, protocol):
    from peft import PeftModel

    directory = root / world
    directory.mkdir(exist_ok=True)
    with FileLock(str(directory / "run.lock")):
        adapter = train_rows(config, rows, directory / "adapter", config["experiment"]["seed"], adapter=world)
        clear_model_memory()
        out = directory / "answers"
        fingerprint = dict(protocol=digest(protocol), adapter_sha256=weight_digest(adapter), world=world)
        guard(out, fingerprint)
        missing = [f for f in families if not (out / (f["id"] + ".json")).is_file()]
        if missing:
            base = load_base_model(config["model"], training=False)
            if "hub_commit" in protocol["base"] and base.config._commit_hash != protocol["base"]["hub_commit"]:
                raise ValueError("Base-model revision changed")
            model = PeftModel.from_pretrained(base, adapter, is_trainable=False)
            model.eval()
            for f in missing:
                records = evaluate_family(model, tokenizer, f, config, protocol["batch_size"],
                                          protocol["max_new_tokens"])
                write_json(out / (f["id"] + ".json"), records)
            del model, base
            clear_model_memory()
        write_json(out / "_SUCCESS.json", dict(**fingerprint, families=len(families)))


def run(config, world="both", count=None, seed=None, smoke=False, check=False, train_seed=None):
    seed = int(config["experiment"]["seed"] if seed is None else seed)
    train_seed = seed if train_seed is None else int(train_seed)
    if min(seed, train_seed) < 0 or max(seed, train_seed) >= 2**32:
        raise ValueError("Seeds must be between 0 and 2**32 - 1")
    count = (4 if smoke else 128) if count is None else count
    run_name = f"seed{seed}_n{count}"
    if train_seed != seed:
        run_name += f"_train{train_seed}"
    root = output_dir(config) / "competing_memory_swap_v1" / ("smoke" if smoke else "full") / run_name
    cfg = {key: config[key] for key in ("model", "lora", "prompting") if key in config}
    cfg["experiment"] = dict(seed=train_seed, design_seed=seed, output_dir=str(root))
    if smoke:
        cfg["lora"] = dict(cfg["lora"], epochs=1)
    collection = config.get("collection", {})
    batch_size, max_new = int(collection.get("batch_size", 4)), int(collection.get("max_new_tokens", 24))
    if batch_size < 1 or max_new < 1:
        raise ValueError("Positive collection.batch_size and max_new_tokens are required")
    tokenizer = load_tokenizer(cfg["model"])
    families, rows, checks = prepare(cfg, tokenizer, count, seed, max_new)
    print(f"{checks['blocks']} matched blocks, {checks['changed_rows']} exchanged facts, "
          f"{checks['examples_per_world']} training questions per world. Output: {root}", flush=True)
    if check:
        return root
    if config["model"].get("load_in_4bit") and not torch.cuda.is_available():
        raise RuntimeError("This 4-bit configuration requires a GPU allocation")
    protocol = identity(cfg, tokenizer, checks, families, batch_size, max_new)
    root.mkdir(parents=True, exist_ok=True)
    shared = FileLock(str(root / "protocol.lock"))
    with shared:
        guard(root, protocol)
        write_json(root / "design.json", families)
    for w in (WORLDS if world == "both" else [world]):
        if w not in WORLDS:
            raise ValueError(f"Unknown world {w}")
        print(f"Training and evaluating {w}", flush=True)
        run_world(root, w, cfg, tokenizer, families, rows[w], protocol)
    with shared:
        answer_dirs = {w: root / w / "answers" for w in WORLDS}
        if all((d / "_SUCCESS.json").is_file() for d in answer_dirs.values()):
            records = {}
            for w, d in answer_dirs.items():
                marker = read_json(d / "_SUCCESS.json")
                if marker["protocol"] != digest(protocol) or marker["world"] != w or marker["families"] != count:
                    raise ValueError(f"Results from an incompatible {w} run")
                records[w] = {f["id"]: read_json(d / (f["id"] + ".json")) for f in families}
            write_report(root, summarize(families, records, cfg, seed))
            print(f"Results: {root / 'REPORT.md'}", flush=True)
        else:
            print("This world is complete. The second completed world writes the paired report.", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--world", choices=["both", *WORLDS], default="both")
    parser.add_argument("--families", type=int, help="Even count. Defaults to 128 (4 in smoke mode).")
    parser.add_argument("--seed", type=int, help="Design and shared training seed. Defaults to config.")
    parser.add_argument("--train-seed", type=int, help="Change only the shared training seed, keeping the same families.")
    parser.add_argument("--smoke", action="store_true", help="One epoch in a separate output tree.")
    parser.add_argument("--check", action="store_true", help="Audit design and tokenization without training.")
    args = parser.parse_args()
    run(load_config(args.config), args.world, args.families, args.seed, args.smoke, args.check, args.train_seed)


if __name__ == "__main__":
    main()
