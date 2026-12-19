"""Probe the original similar-name experiment with inference-only name substitutions."""
import argparse
import hashlib
from itertools import product
from pathlib import Path
import random

import torch
from filelock import FileLock
from peft import PeftModel

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, weight_digest, write_json
from .exposure_followup import guard
from .memory_swap import answer_span, clear_model_memory, forced_scores, generate, identity
from .memory_swap_cue_report import CONDITIONS, PRIMARY, summarize, write_report
from .memory_swap_design import ROLES, WORLDS, questions
from .modeling import load_base_model, load_tokenizer, user_prompt
from .synthetic import SYLLABLES


def build_queries(families, cfg, tok, seed):
    """Choose all new names before inspecting adapter answers."""
    rng = random.Random(f"memory-swap-cues-v1/{seed}")
    names = {name for f in families for name in f["names"].values()}
    used_words = {n.split("-")[0] for n in names} | {n.split()[-1] for n in names}

    def encode(s):
        return tuple(tok.encode(s, add_special_tokens=False))

    name_ids = {encode(n) for n in names}
    trained_prefix_ids = {encode(n.split("-")[0]) for n in names}
    vocabulary = sorted({"".join(x).capitalize() for x in product(SYLLABLES, repeat=3)} - used_words)
    rng.shuffle(vocabulary)
    new_surnames = vocabulary[:len(families)]
    unseen = {}
    for word in vocabulary[len(families):]:
        ids = encode(word)
        if ids and tok.unk_token_id not in ids and not any(
                ids[:len(prefix)] == prefix for prefix in trained_prefix_ids):
            unseen.setdefault(len(ids), []).append(word)

    result = {}
    for f, surname in zip(families, new_surnames, strict=True):
        used_suffixes = {n.split("-")[1].split()[0] for n in f["names"].values()}
        suffixes = rng.sample([s for s in SYLLABLES if s not in used_suffixes], 2)
        variants = {}
        for i, (role, suffix) in enumerate(zip(ROLES[2:], suffixes, strict=True)):
            name = f["names"][role]
            prefix = name.split("-")[0]
            other = f["names"][ROLES[1-i]].split("-")[0]
            pool = unseen.get(len(encode(prefix)), [])
            if not pool:
                raise ValueError(f"No unused prefix with matching token length for {prefix}")
            neutral = pool.pop()
            variants[role] = dict(familiar=name,
                                  new_suffix=f"{prefix}-{suffix} {name.split()[-1]}",
                                  same_prefix=f"{prefix}-{suffix} {surname}",
                                  opposite_prefix=f"{other}-{suffix} {surname}",
                                  unseen_prefix=f"{neutral}-{suffix} {surname}")
            for condition, variant in variants[role].items():
                if condition == "familiar":
                    continue
                ids, stem_ids = encode(variant), encode(variant.split("-")[0])
                if (variant in names or ids in name_ids or tok.unk_token_id in ids
                        or not stem_ids or ids[:len(stem_ids)] != stem_ids):
                    raise ValueError(f"New name collided or changed prefix during tokenization: {variant}")
                names.add(variant)
                name_ids.add(ids)
        rows = []
        for q in questions(f, cfg):
            if q["relation"] != "occupation":
                continue
            role = q["role"]
            choices = {"source": f["names"][role]} if role in ROLES[:2] else variants[role]
            for condition, name in choices.items():
                original = f["names"][role]
                if q["question"].count(original) != 1:
                    raise ValueError("Expected one occurrence of the queried name")
                rows.append(dict(key=f"{condition}/{q['key']}", original_key=q["key"], role=role,
                                 condition=condition, name=name, question=q["question"].replace(original, name, 1)))
        result[f["id"]] = rows
    return result


def validate_queries(families, all_queries, tok, cfg, maximum):
    limit = int(cfg["model"]["max_sequence_length"])
    for family in families:
        queries = all_queries[family["id"]]
        if len(queries) != 4 * (1+len(CONDITIONS)) or len({q["question"] for q in queries}) != len(queries):
            raise ValueError("Unexpected number of distinct occupation questions")
        reference = {}
        for q in queries:
            prompt = user_prompt(tok, q["question"])
            for job in family["jobs"]:
                prefix, answer = answer_span(tok, prompt, job, limit)
                if len(prefix) + maximum > limit or len(answer) > maximum:
                    raise ValueError("The generation or answer token budget is insufficient")
                if reference.setdefault(job, answer) != answer:
                    raise ValueError("Candidate answer tokenization changed under a name substitution")


def evaluate_family(model, tok, f, queries, cfg, batch_size, maximum):
    records = {}
    for start in range(0, len(queries), batch_size):
        batch = queries[start:start+batch_size]
        prompts = [user_prompt(tok, q["question"]) for q in batch]
        responses = generate(model, tok, prompts, maximum)
        spans = [answer_span(tok, prompt, job, int(cfg["model"]["max_sequence_length"]))
                 for prompt in prompts for job in f["jobs"]]
        scores = iter(forced_scores(model, spans, tok.pad_token_id))
        for q, response in zip(batch, responses, strict=True):
            records[q["key"]] = dict(question=q["question"], logp=[next(scores), next(scores)], **response)
    return records


def load_source(root, design_seed, train_seed):
    manifest = read_json(root / "manifest.json")
    families = read_json(root / "design.json")
    if (manifest["design_seed"] != design_seed or manifest["train_seed"] != train_seed
            or digest(families) != manifest["design_sha256"]):
        raise ValueError(f"Original run identity differs: {root}")
    saved, adapters, weights = {}, {}, {}
    for world in WORLDS:
        out = root / world / "answers"
        adapter = root / world / "adapter" / "final"
        marker = read_json(out / "_SUCCESS.json")
        checksum = weight_digest(adapter)
        if (marker.get("protocol") != digest(manifest) or marker.get("world") != world
                or marker.get("families") != len(families) or marker.get("adapter_sha256") != checksum):
            raise ValueError(f"Original {world} answers and adapter do not match in {root}")
        adapters[world], weights[world] = adapter, checksum
        saved[world] = {f["id"]: read_json(out / (f["id"]+".json")) for f in families}
    return manifest, families, saved, adapters, weights


def run(config, design_seed, train_seed, count=128, smoke=False, check=False):
    name = f"seed{design_seed}_n{count}" + (f"_train{train_seed}" if train_seed != design_seed else "")
    source = output_dir(config) / "competing_memory_swap_v1" / ("smoke" if smoke else "full") / name
    manifest, families, saved, adapters, weights = load_source(source, design_seed, train_seed)
    if len(families) != count:
        raise ValueError("Original family count does not match")
    cfg = {k: manifest[k] for k in ("model", "lora", "prompting")}
    cfg["experiment"] = dict(seed=train_seed, design_seed=design_seed, output_dir=str(source))
    if cfg["model"].get("load_in_4bit") and not check and not torch.cuda.is_available():
        raise RuntimeError("Use a GPU allocation for this quantized model")
    tok = load_tokenizer(cfg["model"])
    batch, maximum = manifest["batch_size"], manifest["max_new_tokens"]
    current = identity(cfg, tok, manifest["training"], families, batch, maximum)
    if any(current[k] != manifest[k] for k in ("base", "tokenizer_sha256")):
        raise ValueError("Cached base weights or tokenizer changed since the original experiment")
    queries = build_queries(families, cfg, tok, design_seed)
    validate_queries(families, queries, tok, cfg, maximum)
    root = source / "name_cue_v1"
    print(f"Validated {count} original families and {sum(map(len, queries.values()))} questions per adapter. "
          f"Output: {root}", flush=True)
    if check:
        return root
    provenance = dict(source=digest(manifest), weights=weights, queries=digest(queries), primary=PRIMARY,
                      inference=current, code={mod: hashlib.sha256(
                          Path(__file__).with_name(mod+".py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for mod in ("memory_swap_cues", "memory_swap_cue_report")})
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock")):
        guard(root, provenance)
        write_json(root / "queries.json", queries)
        data = {}
        for world in WORLDS:
            directory = root / world
            directory.mkdir(exist_ok=True)
            guard(directory, dict(protocol=digest(provenance), world=world))
            missing = [f for f in families if not (directory / (f["id"]+".json")).is_file()]
            print(f"{world}: {len(missing)} families remaining", flush=True)
            if missing:
                base = load_base_model(cfg["model"], training=False)
                if "hub_commit" in manifest["base"] and base.config._commit_hash != manifest["base"]["hub_commit"]:
                    raise ValueError("The base revision changed during evaluation")
                model = PeftModel.from_pretrained(base, adapters[world], is_trainable=False)
                model.eval()
                for i, f in enumerate(missing, 1):
                    records = evaluate_family(model, tok, f, queries[f["id"]], cfg, batch, maximum)
                    write_json(directory / (f["id"]+".json"), records)
                    if i % 16 == 0 or i == len(missing):
                        print(f"{world}: {i}/{len(missing)} missing families evaluated", flush=True)
                del model, base
                clear_model_memory()
            data[world] = {f["id"]: read_json(directory / (f["id"]+".json")) for f in families}
        report = summarize(families, queries, data, saved, design_seed)
        write_report(root, report, manifest)
    print(f"Results: {root / 'REPORT.md'}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Design seed of a completed occupation swap.")
    parser.add_argument("--train-seed", type=int, nargs="+", help="One or more completed training seeds.")
    parser.add_argument("--families", type=int, help="Family count of the completed source run.")
    parser.add_argument("--smoke", action="store_true", help="Read a previously completed smoke run.")
    parser.add_argument("--check", action="store_true", help="Validate inputs and names without generation.")
    args = parser.parse_args()
    for train_seed in args.train_seed or [args.seed]:
        run(load_config(args.config), args.seed, train_seed,
            args.families or (4 if args.smoke else 128), args.smoke, args.check)


if __name__ == "__main__":
    main()
