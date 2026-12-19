"""Replicate competing-memory transfer and early MLP localization on PopQA."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from peft import PeftModel

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, weight_digest, write_json
from .exposure_followup import guard
from .memory_swap import answer_span, clear_model_memory, generate, identity
from .memory_swap_internal_measure import adapter_groups, batches, hybrid, score_plans
from .memory_swap_token_mlp import early_mlps, score_region
from .modeling import load_base_model, load_tokenizer, user_prompt
from .prompting import apply_instruction
from .real_memory_swap_design import (DEFAULT_RELATIONS, ROLES, TEMPLATES, WORLDS, audit,
                                      build_design, questions, training_rows)
from .real_memory_swap_report import summarize, write_report, write_combined
from .train_adapter import train_rows


DATASET = "akariasai/PopQA"
CONDITIONS = ("early_mlp", "prefix", "all_except_prefix", "late_mlp", "early_attention")


class TokenizedDesign:
    def __init__(self, config, tokenizer, max_new):
        self.config = config
        self.tokenizer = tokenizer
        self.max_new = max_new
        self.limit = int(config["model"]["max_sequence_length"])
        if not tokenizer.is_fast or tokenizer.eos_token_id is None or tokenizer.pad_token_id is None:
            raise ValueError("A fast tokenizer with EOS and pad tokens is required")

    def prompt(self, question):
        return user_prompt(self.tokenizer, apply_instruction(self.config, question))

    @lru_cache(maxsize=16384)
    def span(self, prompt, answer):
        return answer_span(self.tokenizer, prompt, answer, self.limit)

    def signature(self, fact):
        try:
            q = questions(fact["relation"], fact["name"], 0)[0]
            return len(self.span(self.prompt(q), fact["answer"])[1])
        except ValueError:
            return None

    @lru_cache(maxsize=16384)
    def entity_positions(self, prompt, name):
        if prompt.count(name) != 1:
            raise ValueError("Expected one unambiguous entity span")
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        start = prompt.index(name)
        positions = [i for i, (a, b) in enumerate(encoded.offset_mapping)
                     if a < start + len(name) and b > start and b > a]
        if not positions or len(encoded.input_ids) + self.max_new > self.limit:
            raise ValueError("Entity alignment or generation length failed")
        return list(encoded.input_ids), list(encoded.offset_mapping), start, positions

    def shared_positions(self, prompt, other_prompt, name, other_name, cue):
        ids, offsets, start, positions = self.entity_positions(prompt, name)
        other_ids, other_offsets, other_start, other_positions = self.entity_positions(other_prompt, other_name)
        first = [i for i in positions if offsets[i][1] <= start + len(cue)]
        second = [i for i in other_positions if other_offsets[i][1] <= other_start + len(cue)]
        if (not first or first != second or ids[:first[-1]+1] != other_ids[:second[-1]+1]):
            raise ValueError("The two real names do not have identical token histories through the lexical cue")
        return first

    def plans(self, family):
        facts = family["facts"]
        roles = tuple(role for role in ROLES if role in facts)
        relation = family["relation"]
        answers = [facts[role]["answer"] for role in ROLES[:2]]
        # Both candidate answers must be stable and length-matched on both training subjects.
        for role in ROLES[:2]:
            for q in questions(relation, facts[role]["name"], 0):
                spans = [self.span(self.prompt(q), answer) for answer in answers]
                self.validate_spans(spans)
        by_role = {role: [self.prompt(q) for q in questions(relation, facts[role]["name"], 1)]
                   for role in roles}
        plans = []
        for template in range(2):
            shared = self.shared_positions(by_role["near_source"][template],
                                           by_role["near_target"][template],
                                           facts["near_source"]["name"], facts["near_target"]["name"], family["cue"])
            for role in roles:
                prompt = by_role[role][template]
                ids, _, _, positions = self.entity_positions(prompt, facts[role]["name"])
                prefix = shared if role in ("near_source", "near_target") else positions[:len(shared)]
                if len(prefix) != len(shared):
                    raise ValueError("Control name has too few tokens for a matched-size intervention")
                candidates = answers[::-1] if role == "far_source" else answers
                spans = [self.span(prompt, answer) for answer in candidates]
                self.validate_spans(spans)
                if spans[0][0] != ids:
                    raise ValueError("Candidate scoring and token alignment disagree")
                # score_region uses the same partition contract as the synthetic run.
                regions = dict(prefix=prefix, suffix=[i for i in positions if i not in prefix],
                               surname=[], boundary=[], other_prompt=[i for i in range(len(ids)) if i not in positions])
                plans.append(dict(key=f"{role}/{template}", role=role, template=template,
                                  prompt=prompt, spans=spans, candidates=candidates, regions=regions))
        return plans

    def validate_spans(self, spans):
        if (spans[0][0] != spans[1][0] or spans[0][1] == spans[1][1]
                or len(spans[0][1]) != len(spans[1][1])
                or len(spans[0][1]) - 1 >= self.max_new):
            raise ValueError("Candidate answers must be distinct, stable, length-matched and fit generation")


def code_hashes():
    names = ("real_memory_swap", "real_memory_swap_design", "real_memory_swap_report",
             "memory_swap_token_mlp", "memory_swap_internal_measure")
    return {name: hashlib.sha256(Path(__file__).with_name(name + ".py").read_bytes().replace(
        b"\r\n", b"\n")).hexdigest() for name in names}


def configs(config, root, second_model, seed, train_seed, smoke):
    result = {}
    for label, name in (("llama", config["model"]["name_or_path"]), ("second", second_model)):
        cfg = {key: deepcopy(config[key]) for key in ("model", "lora")}
        cfg["model"]["name_or_path"] = name
        cfg["prompting"] = {"instruction": "Answer with only the short factual answer."}
        cfg["experiment"] = dict(seed=train_seed, design_seed=seed, output_dir=str(root / label))
        if smoke:
            cfg["lora"]["epochs"] = 1
        result[label] = cfg
    if result["llama"]["model"]["name_or_path"] == second_model:
        raise ValueError("Supply a distinct second model family")
    return result


def prepare(root, tokenized, relations, blocks, seed, revision):
    manifest = dict(dataset=DATASET, revision=revision, seed=seed, relations=list(relations),
                    blocks_per_relation=blocks, code=code_hashes(),
                    tokenizers={label: digest([t.tokenizer.backend_tokenizer.to_str(), t.tokenizer.chat_template,
                                               t.tokenizer.special_tokens_map, t.config["model"],
                                               t.config["prompting"], t.max_new]) for label, t in tokenized.items()})
    with FileLock(str(root / "design.lock")):
        guard(root, manifest)
        path = root / "design.json"
        if path.exists():
            saved = read_json(path)
            if saved["sha256"] != digest(saved["families"]):
                raise ValueError("Saved design checksum changed")
            return saved
        from datasets import load_dataset

        dataset = load_dataset(DATASET, split="test", revision=revision)
        def signature(fact):
            lengths = tuple(t.signature(fact) for t in tokenized.values())
            return None if None in lengths else lengths

        def validate(family):
            try:
                for t in tokenized.values():
                    t.plans(family)
                return True
            except ValueError:
                return False

        def validate_cue(near, target, cue):
            try:
                for t in tokenized.values():
                    for a, b in zip(questions(near["relation"], near["name"], 1),
                                    questions(target["relation"], target["name"], 1)):
                        t.shared_positions(t.prompt(a), t.prompt(b), near["name"], target["name"], cue)
                return True
            except ValueError:
                return False

        families, counts = build_design(dataset, relations, blocks, seed, signature, validate, validate_cue)
        saved = dict(families=families, counts=counts, sha256=digest(families),
                     dataset_fingerprint=dataset._fingerprint)
        write_json(path, saved)
        return saved


def generated_answers(model, tokenizer, plans, batch, max_new):
    result = []
    for chunk in batches(plans, batch):
        result.extend(generate(model, tokenizer, [q["prompt"] for q in chunk], max_new))
    return result


def measure(model, tokenizer, plans, batch, max_new, groups, band, mlps):
    core = model.get_base_model()
    model.set_adapter("original")
    model.requires_grad_(False)
    with model.disable_adapter():
        base = generated_answers(model, tokenizer, plans, batch, max_new)
        base_scores = score_plans(core, plans, batch, tokenizer.pad_token_id).tolist()
    clean, generations, interventions, errors = {}, {}, {c: {} for c in CONDITIONS}, {}
    early_sites = list(groups[band].values())
    late = [key for key in groups if key.endswith("/mlp")][-1]
    early_attn = band.replace("/mlp", "/attention")
    for recipient, donor in (WORLDS, WORLDS[::-1]):
        model.set_adapter(recipient)
        model.requires_grad_(False)
        generations[recipient] = generated_answers(model, tokenizer, plans, batch, max_new)
        clean[recipient] = score_plans(core, plans, batch, tokenizer.pad_token_id).tolist()
        with hybrid(model, recipient, donor, early_sites):
            direct = score_plans(core, plans, batch, tokenizer.pad_token_id)
        all_tokens = score_region(core, plans, batch, tokenizer.pad_token_id, mlps, recipient, donor, "all_tokens")
        error = float(np.abs(all_tokens - direct).max())
        if not np.isfinite(error) or error > 0.05:
            raise RuntimeError(f"All-token MLP patch failed to reproduce direct interchange: {error:.4f}")
        errors[recipient] = error
        interventions["early_mlp"][recipient] = direct.tolist()
        for condition in ("prefix", "all_except_prefix"):
            interventions[condition][recipient] = score_region(
                core, plans, batch, tokenizer.pad_token_id, mlps, recipient, donor, condition).tolist()
        for condition, label in (("late_mlp", late), ("early_attention", early_attn)):
            if label == band or label not in groups:
                raise ValueError("The existing LoRA configuration must cover early attention and early/late MLPs")
            with hybrid(model, recipient, donor, list(groups[label].values())):
                interventions[condition][recipient] = score_plans(core, plans, batch, tokenizer.pad_token_id).tolist()
    return dict(base=base, base_scores=base_scores, clean=clean, generations=generations, interventions=interventions,
                full_swap_max_score_error=errors, keys=[q["key"] for q in plans])


def run_model(root, cfg, tokenized, saved, batch, max_new, train_seed, check):
    families = saved["families"]
    tokenizer = tokenized.tokenizer
    rows = {w: training_rows(families, w, lambda q: apply_instruction(cfg, q), train_seed) for w in WORLDS}
    checks = audit(families, rows)
    checks["row_digests"] = {world: digest(value) for world, value in rows.items()}
    checks["dataset_fingerprint"] = saved["dataset_fingerprint"]
    plans = {family["id"]: tokenized.plans(family) for family in families}
    print(f"{cfg['model']['name_or_path']}: {checks['families']} families, "
          f"{checks['examples_per_world']} training examples per world", flush=True)
    if check:
        return
    protocol = identity(cfg, tokenizer, checks, families, batch, max_new)
    protocol.update(real_experiment_code=code_hashes(), plans=digest(plans))
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock")):
        guard(root, protocol)
        write_json(root / "plans.json", plans)
        adapters = {}
        for world in WORLDS:
            print(f"{root.name}: {world} adapter", flush=True)
            adapters[world] = train_rows(cfg, rows[world], root / world / "adapter", train_seed, adapter=world)
            clear_model_memory()
        directory = root / "measurements"
        guard(directory, dict(protocol=digest(protocol), weights={w: weight_digest(p) for w, p in adapters.items()}))
        paths = {f["id"]: directory / (f["id"] + ".json") for f in families}
        missing = [f for f in families if not paths[f["id"]].exists()]
        print(f"{root.name}: {len(missing)} families left to measure", flush=True)
        if missing:
            base = load_base_model(dict(cfg["model"], attn_implementation="eager"), training=False)
            if "hub_commit" in protocol["base"] and base.config._commit_hash != protocol["base"]["hub_commit"]:
                raise ValueError("Base checkpoint revision changed")
            if base.config.model_type not in ("llama", "qwen2", "mistral"):
                raise ValueError("Expected a Llama, Qwen2 or Mistral decoder")
            model = PeftModel.from_pretrained(base, adapters["original"], adapter_name="original", is_trainable=False)
            model.load_adapter(adapters["swapped"], adapter_name="swapped", is_trainable=False)
            model.eval()
            model.requires_grad_(False)
            for adapter in model.peft_config.values():
                if adapter.bias != "none" or adapter.modules_to_save or getattr(adapter, "use_dora", False):
                    raise ValueError("Interchange requires additive projection-only LoRA")
            groups = adapter_groups(model.get_base_model())
            band, mlps = early_mlps(model.get_base_model())
            write_json(directory / "bands.json", dict(early=band, groups=list(groups)))
            for i, family in enumerate(missing, 1):
                fid = family["id"]
                result = measure(model, tokenizer, plans[fid], batch, max_new, groups, band, mlps)
                write_json(paths[fid], result)
                if i % 4 == 0 or i == len(missing):
                    print(f"{root.name}: {i}/{len(missing)} missing families measured", flush=True)
            del model, base
            clear_model_memory()
        records = {fid: read_json(path) for fid, path in paths.items()}
        report = summarize(families, records, cfg["experiment"]["design_seed"])
        report.update(model=cfg["model"]["name_or_path"], design=saved["sha256"],
                      bands=read_json(directory / "bands.json"), training=checks, counts=saved["counts"])
        write_json(root / "summary.json", report)
        write_report(root / "REPORT.md", report)
    print(f"Results: {root / 'REPORT.md'}", flush=True)


def run(config, args):
    blocks = args.blocks_per_relation if args.blocks_per_relation is not None else (2 if args.smoke else 16)
    train_seed = args.seed if args.train_seed is None else args.train_seed
    if blocks < 1 or not 0 <= args.seed < 2**32 or not 0 <= train_seed < 2**32:
        raise ValueError("Use positive block counts and seeds in [0, 2**32)")
    relations = tuple(dict.fromkeys(args.relations))
    relation_tag = "-".join(relation.replace(" ", "_") for relation in relations)
    root = (output_dir(config) / "real_memory_swap_v1" / ("smoke" if args.smoke else "full")
            / f"seed{args.seed}_train{train_seed}_b{blocks}_{relation_tag}")
    root.mkdir(parents=True, exist_ok=True)
    cfgs = configs(config, root, args.second_model, args.seed, train_seed, args.smoke)
    batch = int(config.get("collection", {}).get("batch_size", 4))
    max_new = int(config.get("collection", {}).get("max_new_tokens", 24))
    if min(batch, max_new) < 1:
        raise ValueError("Positive batch size and generation length required")
    tokenized = {label: TokenizedDesign(cfg, load_tokenizer(cfg["model"]), max_new) for label, cfg in cfgs.items()}
    saved = prepare(root, tokenized, relations, blocks, args.seed, args.dataset_revision)
    print(f"Frozen design {saved['sha256']}; counts: {saved['counts']}; output: {root}", flush=True)
    if not args.check and not torch.cuda.is_available():
        raise RuntimeError("Request a GPU for adapter training and intervention")
    for label in cfgs if args.model == "both" else (args.model,):
        run_model(root / label, cfgs[label], tokenized[label], saved, batch, max_new, train_seed, args.check)
        if not args.check:
            with FileLock(str(root / "report.lock")):
                reports = [read_json(root / key / "summary.json") for key in cfgs
                           if (root / key / "summary.json").exists()]
                if any(r["design"] != saved["sha256"] for r in reports):
                    raise ValueError("Model reports use different designs")
                write_combined(root / "REPORT.md", reports, len(cfgs))
                print(f"Combined results: {root / 'REPORT.md'}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--second-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--model", choices=("both", "llama", "second"), default="both")
    parser.add_argument("--relations", nargs="+", choices=list(TEMPLATES), default=list(DEFAULT_RELATIONS))
    parser.add_argument("--blocks-per-relation", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-seed", type=int)
    parser.add_argument("--dataset-revision", default=None, help="Optional pinned PopQA Hub revision")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true", help="Build and audit the full design without training")
    args = parser.parse_args()
    run(load_config(args.config), args)


if __name__ == "__main__":
    main()
