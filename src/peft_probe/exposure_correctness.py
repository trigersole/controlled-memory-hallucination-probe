"""Controlled fictional-fact exposure x supplied-answer correctness experiment.

CPU analysis needs NumPy only; model dependencies are imported by prepare/collect.
Run with python -m peft_probe.exposure_correctness --help.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from .config import load_config, output_dir, validate_source_run
from .within_question import evaluate_within_question, pooled_auroc

SOURCES = ("base", "adapter_a", "adapter_b")
SCHEMA = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_settings(settings):
    for key in ("rank", "random_subspaces", "batch_size", "shard_size",
                "max_sequence_length", "bootstrap_samples"):
        if type(settings.get(key)) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    layers = settings.get("layers")
    if not layers or any(type(x) is not int for x in layers) or len(set(layers)) != len(layers):
        raise ValueError("layers must be distinct integer indices")
    name = settings.get("run_name", "")
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError("run_name must be a simple directory name")
    if type(settings.get("seed")) is not int:
        raise ValueError("seed must be an integer")


def root(config, settings):
    return output_dir(config) / "exposure_correctness" / settings["run_name"]


def make_candidates(facts, values, encode, question, prompt, settings):
    """Choose negatives without model scores; prefer exact answer-token length."""
    rows, seen, entity_splits = [], set(), {}
    for fact in sorted(facts, key=lambda x: x["fact_id"]):
        if fact["adapter_assignment"] not in ("a", "b"):
            continue
        split = fact["detector_split"]
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unexpected assigned fact split: {split}")
        if fact["fact_id"] in seen:
            raise ValueError("Duplicate fact ID")
        seen.add(fact["fact_id"])
        entity = fact["entity_id"]
        if entity_splits.setdefault(entity, split) != split:
            raise ValueError("Entity leakage across detector splits")
        correct = fact["value"].strip()
        correct_ids = encode(" " + correct)
        negatives = [v for v in values[fact["relation"]] if v.strip().casefold() != correct.casefold()]
        if not negatives:
            raise ValueError("No wrong answer available for relation")
        wrong = min(negatives, key=lambda v: (
            abs(len(encode(" " + v)) - len(correct_ids)),
            abs(len(v.split()) - len(correct.split())),
            digest([settings["seed"], fact["fact_id"], v]),
        ))
        q = question(fact)
        prompt_ids = encode(prompt(q))
        for label, answer in ((1, correct), (0, wrong)):
            answer_ids = encode(" " + answer)
            ids = prompt_ids + answer_ids
            if not prompt_ids or not answer_ids or len(ids) > settings["max_sequence_length"]:
                raise ValueError(f"Empty or overlength replay: {fact['fact_id']}")
            rows.append(dict(
                row_id=f"{fact['fact_id']}:{label}", fact_id=fact["fact_id"],
                entity_id=entity, relation=fact["relation"], split=split,
                adapter_assignment=fact["adapter_assignment"], question=q, answer=answer,
                correct=label, input_ids=ids, answer_tokens=len(answer_ids),
                answer_words=len(answer.split()),
                exact_length_match=len(encode(" " + wrong)) == len(correct_ids),
            ))
    if {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError("Need nonempty train, validation and test splits")
    return rows


def prepare(config, settings):
    from .modeling import load_tokenizer, user_prompt
    from .prompting import synthetic_eval_question
    from .synthetic import RELATIONS

    source = validate_source_run(config)
    facts = [json.loads(line) for line in (source / "data/facts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    tokenizer = load_tokenizer(config["model"])
    rows = make_candidates(
        facts, {k: v["values"] for k, v in RELATIONS.items()},
        lambda text: tokenizer(text, add_special_tokens=False)["input_ids"],
        lambda row: synthetic_eval_question(config, row),
        lambda text: user_prompt(tokenizer, text), settings,
    )
    payload = dict(schema=SCHEMA, settings=settings, model=config["model"],
                   source=str(source), facts_sha256=digest(facts), rows=rows,
                   pad_token_id=tokenizer.pad_token_id)
    payload["digest"] = digest(payload)
    path = root(config, settings) / "candidates.json"
    if path.exists() and read_json(path) != payload:
        raise ValueError("Prepared inputs changed; use a new run_name")
    write_json(path, payload)
    return path


def corpus(config, settings):
    saved = read_json(root(config, settings) / "candidates.json")
    checksum = saved.pop("digest")
    if digest(saved) != checksum or saved["settings"] != settings or saved["model"] != config["model"]:
        raise ValueError("Candidate/settings mismatch; prepare a new run_name")
    source = validate_source_run(config)
    facts = [json.loads(line) for line in (source / "data/facts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if str(source) != saved["source"] or digest(facts) != saved["facts_sha256"]:
        raise ValueError("Source facts changed")
    saved["digest"] = checksum
    return saved


def weight_digest(directory):
    files = sorted(p for p in directory.iterdir() if p.suffix in (".json", ".safetensors", ".bin"))
    if not any(p.suffix in (".safetensors", ".bin") for p in files):
        raise FileNotFoundError(f"Adapter weights missing: {directory}")
    checksum = hashlib.sha256()
    for path in files:
        checksum.update(path.name.encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                checksum.update(block)
    return checksum.hexdigest()


def read_shard(path, expected_ids, provenance, layers):
    with np.load(path, allow_pickle=False) as saved:
        if saved["provenance"].item() != provenance or saved["row_ids"].tolist() != expected_ids:
            raise ValueError(f"Shard provenance/order mismatch: {path}")
        result = {str(layer): saved[str(layer)].copy() for layer in layers}
        for value in result.values():
            if value.ndim != 2 or value.shape[0] != len(expected_ids) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid feature tensor: {path}")
        likelihood = saved["likelihood"].copy()
        if likelihood.shape != (len(expected_ids),) or not np.isfinite(likelihood).all():
            raise ValueError(f"Invalid likelihood: {path}")
    return result, likelihood


def collect(config, settings, source):
    import torch
    from .modeling import load_base_model, model_device

    data = corpus(config, settings)
    directory = root(config, settings) / "features" / source
    adapter = Path(data["source"]) / "adapters" / source / "final"
    if source != "base" and not (adapter / "_SUCCESS.json").exists():
        raise FileNotFoundError(f"Completed adapter required: {adapter}")
    identity = dict(corpus=data["digest"], source=source,
                    weights=weight_digest(adapter) if source != "base" else None)
    model = load_base_model(config["model"], training=False)
    identity["model_commit"] = getattr(model.config, "_commit_hash", None)
    local_model = Path(config["model"]["name_or_path"])
    identity["local_model_weights"] = weight_digest(local_model) if local_model.is_dir() else None
    if not identity["model_commit"] and not identity["local_model_weights"]:
        raise ValueError("Cannot establish base checkpoint identity: use a local checkpoint or a model with a resolved HF commit")
    identity["collector_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity["torch_version"] = str(torch.__version__)
    identity["device_type"] = model_device(model).type
    provenance = digest(identity)
    manifest = directory / "manifest.json"
    if manifest.exists() and read_json(manifest) != identity:
        raise ValueError("Source model/runtime changed; use a new run_name")
    write_json(manifest, identity)
    if source != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    device = model_device(model)
    rows = data["rows"]
    for start in range(0, len(rows), settings["shard_size"]):
        part = rows[start:start + settings["shard_size"]]
        path = directory / f"shard_{start:07d}.npz"
        ids = [r["row_id"] for r in part]
        if path.exists():
            read_shard(path, ids, provenance, settings["layers"])
            continue
        features = {str(layer): [] for layer in settings["layers"]}
        likelihood = []
        for offset in range(0, len(part), settings["batch_size"]):
            batch = part[offset:offset + settings["batch_size"]]
            width = max(len(r["input_ids"]) for r in batch)
            tokens = torch.full((len(batch), width), data["pad_token_id"], dtype=torch.long, device=device)
            mask = torch.zeros_like(tokens)
            answer_mask = torch.zeros_like(tokens, dtype=torch.bool)
            for i, row in enumerate(batch):
                tokens[i, -len(row["input_ids"]):] = torch.tensor(row["input_ids"], device=device)
                mask[i, -len(row["input_ids"]):] = 1
                answer_mask[i, -row["answer_tokens"]:] = True
            with torch.inference_mode():
                output = model(input_ids=tokens, attention_mask=mask, output_hidden_states=True, use_cache=False, return_dict=True)
                resolved = [layer if layer >= 0 else len(output.hidden_states) + layer for layer in settings["layers"]]
                if len(set(resolved)) != len(resolved) or any(i < 0 or i >= len(output.hidden_states) for i in resolved):
                    raise ValueError("Invalid or duplicate resolved layer")
                for layer, index in zip(settings["layers"], resolved, strict=True):
                    features[str(layer)].append(output.hidden_states[index][:, -1].float().cpu().numpy())
                positions = answer_mask[:, 1:].nonzero(as_tuple=True)
                logp = output.logits[:, :-1][positions].float().log_softmax(-1)
                chosen = logp.gather(1, tokens[:, 1:][positions].unsqueeze(1)).squeeze(1)
                sums = torch.zeros(len(batch), device=device).scatter_add_(0, positions[0], chosen)
                likelihood.extend((sums / answer_mask.sum(1)).cpu().tolist())
                del output, logp, chosen, sums
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, provenance=provenance, row_ids=np.array(ids),
                                likelihood=np.array(likelihood),
                                **{k: np.concatenate(v) for k, v in features.items()})
        temporary.replace(path)
        read_shard(path, ids, provenance, settings["layers"])
        print(f"{source}: {min(start + len(part), len(rows))}/{len(rows)} rows", flush=True)
    write_json(directory / "_SUCCESS.json", dict(provenance=provenance, rows=len(rows)))
    return directory


def fit_bases(rows, features, rank, random_count, seed):
    train = np.array([r["split"] == "train" and r["correct"] == 1 for r in rows])
    exposed_a = np.array([r["adapter_assignment"] == "a" for r in rows])
    a = np.asarray(features["adapter_a"], dtype=np.float64)
    b = np.asarray(features["adapter_b"], dtype=np.float64)
    base = np.asarray(features["base"], dtype=np.float64)
    exposed = np.where(exposed_a[:, None], a, b)
    withheld = np.where(exposed_a[:, None], b, a)
    matrices = {"exposure": (exposed - withheld)[train],
                "adapter_base": (exposed - base)[train]}
    bases = {}
    for name, matrix in matrices.items():
        _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
        if rank > len(singular) or singular[rank - 1] <= max(matrix.shape) * np.finfo(float).eps * singular[0]:
            raise ValueError(f"Requested rank {rank} exceeds numerical rank for {name}")
        bases[name] = vt[:rank].T
    rng = np.random.default_rng(seed)
    for index in range(random_count):
        bases[f"random_{index}"] = np.linalg.qr(rng.normal(size=(base.shape[1], rank)))[0]
    return bases


def score_rows(rows, features, likelihoods, bases):
    result = []
    for source in SOURCES[1:]:
        delta = np.asarray(features[source], dtype=np.float64) - features["base"]
        energy = (delta ** 2).sum(1)
        scores = {"total_energy": energy, "base_likelihood": likelihoods["base"],
                  "adapter_likelihood": likelihoods[source],
                  "answer_tokens": np.array([r["answer_tokens"] for r in rows]),
                  "answer_words": np.array([r["answer_words"] for r in rows])}
        for name, basis in bases.items():
            projected = ((delta @ basis) ** 2).sum(1)
            scores[name + "_energy"] = projected
            scores[name + "_fraction"] = np.divide(projected, energy, out=np.zeros_like(energy), where=energy > 0)
        for i, row in enumerate(rows):
            result.append({**{k: v for k, v in row.items() if k != "input_ids"},
                           "source": source, "exposed": int(row["adapter_assignment"] == source[-1]),
                           "scores": {k: float(v[i]) for k, v in scores.items()}})
    return result


def evaluate(rows, settings):
    """Shared validation orientation; test cells never choose signs or layers."""
    methods = list(rows[0]["scores"])
    validation = [r for r in rows if r["split"] == "validation"]
    test = [r for r in rows if r["split"] == "test"]
    signs = {}
    for label in ("correct", "exposed"):
        signs[label] = {}
        for method in methods:
            auc = pooled_auroc([r[label] for r in validation], [r["scores"][method] for r in validation])
            if auc is None:
                raise ValueError(f"Validation lacks both classes for {label}")
            signs[label][method] = 1 if auc >= 0.5 else -1

    def report(selected, label, pair_key):
        converted = [dict(fact_id=pair_key(r), group_id=r["entity_id"], question=r["question"],
                          correct=r[label], scores={m: signs[label][m] * r["scores"][m] for m in methods})
                     for r in selected]
        comparisons = [(f"{name}_fraction", "total_energy") for name in ("exposure", "adapter_base")]
        comparisons += [(f"{name}_fraction", f"random_{i}_fraction")
                        for name in ("exposure", "adapter_base") for i in range(settings["random_subspaces"])]
        return evaluate_within_question(converted, methods, settings["bootstrap_samples"], settings["seed"], comparisons)[0]

    result = {"validation_signs": signs, "cells": {}, "correctness": {}, "exposure": {},
              "per_adapter_exposure_auroc": {}}
    for source in (*SOURCES[1:], "pooled"):
        subset = [r for r in test if source == "pooled" or r["source"] == source]
        result["cells"][source] = {}
        if source != "pooled":
            result["per_adapter_exposure_auroc"][source] = {
                f"correct_{c}": {
                    m: pooled_auroc([r["exposed"] for r in subset if r["correct"] == c],
                                    [signs["exposed"][m] * r["scores"][m] for r in subset if r["correct"] == c])
                    for m in methods
                } for c in (0, 1)
            }
        for exposed in (0, 1):
            for correct in (0, 1):
                cell = [r for r in subset if r["exposed"] == exposed and r["correct"] == correct]
                result["cells"][source][f"exposed_{exposed}_correct_{correct}"] = dict(
                    n=len(cell), raw_score_means={m: float(np.mean([r["scores"][m] for r in cell])) if cell else None for m in methods})
            selected = [r for r in subset if r["exposed"] == exposed]
            if not selected:
                raise ValueError(f"Empty test exposure cell for {source}")
            result["correctness"][f"{source}/exposed_{exposed}"] = report(
                selected, "correct", lambda r: r["source"] + ":" + r["fact_id"])
    # Same exact question+answer across A/B; exposure is paired within each candidate.
    for correct in (0, 1):
        selected = [r for r in test if r["correct"] == correct]
        result["exposure"][f"correct_{correct}"] = report(selected, "exposed", lambda r: r["row_id"])
    matched = [r for r in test if r["exact_length_match"]]
    result["exact_length_matched_correctness"] = {
        f"exposed_{e}": report([r for r in matched if r["exposed"] == e], "correct",
                               lambda r: r["source"] + ":" + r["fact_id"])
        for e in (0, 1)
    }
    return result


def analyze(config, settings):
    data = corpus(config, settings)
    rows, features, likelihoods, identities = data["rows"], {}, {}, {}
    for source in SOURCES:
        directory = root(config, settings) / "features" / source
        identity = read_json(directory / "manifest.json")
        identities[source] = identity
        if identity["corpus"] != data["digest"] or identity["source"] != source:
            raise ValueError("Collection corpus/source mismatch")
        if source != "base" and identity["weights"] != weight_digest(Path(data["source"]) / "adapters" / source / "final"):
            raise ValueError("Adapter weights changed after collection")
        provenance = digest(identity)
        if read_json(directory / "_SUCCESS.json") != dict(provenance=provenance, rows=len(rows)):
            raise ValueError("Incomplete collection")
        parts, logs = {str(layer): [] for layer in settings["layers"]}, []
        for start in range(0, len(rows), settings["shard_size"]):
            part = rows[start:start + settings["shard_size"]]
            saved, likelihood = read_shard(directory / f"shard_{start:07d}.npz", [r["row_id"] for r in part], provenance, settings["layers"])
            for layer in parts:
                parts[layer].append(saved[layer])
            logs.append(likelihood)
        features[source] = {layer: np.concatenate(values) for layer, values in parts.items()}
        likelihoods[source] = np.concatenate(logs)
    if len({digest({k: v for k, v in identity.items() if k not in ("source", "weights")}) for identity in identities.values()}) != 1:
        raise ValueError("Base model/runtime differs across sources")
    results = dict(settings=settings, identities=identities, layers={},
                   candidate_counts=dict(Counter(r["split"] for r in rows)),
                   exact_length_match_fraction=float(np.mean([r["exact_length_match"] for r in rows])))
    destination = root(config, settings) / "results"
    destination.mkdir(parents=True, exist_ok=True)
    for layer in settings["layers"]:
        values = {source: features[source][str(layer)] for source in SOURCES}
        if len({v.shape for v in values.values()}) != 1:
            raise ValueError("Source feature shapes differ")
        bases = fit_bases(rows, values, settings["rank"], settings["random_subspaces"], settings["seed"])
        predictions = score_rows(rows, values, likelihoods, bases)
        results["layers"][str(layer)] = evaluate(predictions, settings)
        write_json(destination / f"scores_layer_{layer}.json", predictions)
        temporary = destination / f"bases_layer_{layer}.tmp"
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **bases)
        temporary.replace(destination / f"bases_layer_{layer}.npz")
    write_json(destination / "metrics.json", results)
    write_json(destination / "_SUCCESS.json", dict(corpus=data["digest"], identities=identities))
    return destination / "metrics.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Original fictional A/B training config")
    parser.add_argument("--settings", default="configs/exposure_correctness.yaml")
    parser.add_argument("command", choices=("prepare", "collect", "analyze"))
    parser.add_argument("--source", choices=SOURCES)
    args = parser.parse_args()
    config = load_config(args.config)
    settings = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
    validate_settings(settings)
    if args.command == "prepare":
        print(prepare(config, settings))
    elif args.command == "collect":
        if args.source is None:
            parser.error("collect requires --source")
        print(collect(config, settings, args.source))
    else:
        print(analyze(config, settings))


if __name__ == "__main__":
    main()
