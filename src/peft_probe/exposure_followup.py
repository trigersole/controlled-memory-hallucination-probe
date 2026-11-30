"""Free-generation recall and train-fitted signed directions for fictional LoRA.

Existing exposure_correctness features and results are read-only inputs.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import yaml

from .config import load_config
from . import exposure_correctness as original
from .within_question import evaluate_within_question


def followup_root(config, settings):
    return original.root(config, settings) / "followup_v1"


def normalize_answer(text):
    # Exact token sequence after punctuation/case normalization; no substring grading.
    return " ".join(re.findall(r"\w+", text.casefold()))


def prompt_ids(row):
    count = row["answer_tokens"]
    if not 0 < count < len(row["input_ids"]):
        raise ValueError("Invalid answer span")
    return row["input_ids"][:-count]


def source_identity(config, settings, data, source):
    directory = original.root(config, settings) / "features" / source
    identity = original.read_json(directory / "manifest.json")
    if identity["corpus"] != data["digest"] or identity["source"] != source:
        raise ValueError("Original feature identity mismatch")
    expected = dict(provenance=original.digest(identity), rows=len(data["rows"]))
    if original.read_json(directory / "_SUCCESS.json") != expected:
        raise ValueError("Original feature collection is incomplete")
    if source != "base":
        path = Path(data["source"]) / "adapters" / source / "final"
        if original.weight_digest(path) != identity["weights"]:
            raise ValueError("Adapter changed since original collection")
    return identity


def protocol(data, identities, **extra):
    return dict(corpus=data["digest"], identities=identities,
                followup_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), **extra)


def guard(directory, identity):
    path = directory / "manifest.json"
    if path.exists() and original.read_json(path) != identity:
        raise ValueError(f"Follow-up inputs/code changed; preserve and rename {directory} before rerunning")
    original.write_json(path, identity)


def generate_batch(model, tokenizer, rows, pad_id, max_new_tokens):
    import torch
    from .modeling import model_device

    prompts = [prompt_ids(row) for row in rows]
    width = max(map(len, prompts))
    device = model_device(model)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, tokens in enumerate(prompts):
        ids[i, -len(tokens):] = torch.tensor(tokens, device=device)
        mask[i, -len(tokens):] = 1
    with torch.inference_mode():
        output = model.generate(
            input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
            do_sample=False, num_beams=1, num_return_sequences=1,
            pad_token_id=pad_id, eos_token_id=tokenizer.eos_token_id, use_cache=True,
            return_dict_in_generate=False,
        )
    return tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)


def recall(config, settings, source):
    import torch
    from .modeling import load_base_model, load_tokenizer, model_device

    data = original.corpus(config, settings)
    identity = source_identity(config, settings, data, source)
    tokenizer = load_tokenizer(config["model"])
    model = load_base_model(config["model"], training=False)
    if model_device(model).type != "cuda":
        raise RuntimeError("Recall must run inside a GPU allocation")
    if getattr(model.config, "_commit_hash", None) != identity["model_commit"]:
        raise ValueError("Base-model commit changed")
    model_path = Path(config["model"]["name_or_path"])
    if model_path.is_dir() and original.weight_digest(model_path) != identity["local_model_weights"]:
        raise ValueError("Base-model checkpoint changed")
    if str(torch.__version__) != identity["torch_version"]:
        raise ValueError("Use the original feature-collection PyTorch environment")
    if source != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, Path(data["source"]) / "adapters" / source / "final", is_trainable=False)
    model.eval()
    maximum = int(config.get("collection", {}).get("max_new_tokens", 24))
    if maximum < 1:
        raise ValueError("max_new_tokens must be positive")
    rows = [row for row in data["rows"]
            if row["correct"] == 1 and row["split"] in ("validation", "test")]
    directory = followup_root(config, settings) / "recall" / source
    meta = protocol(data, {source: identity}, max_new_tokens=maximum, decoding="greedy",
                    grading="normalized_exact_match", splits=["validation", "test"])
    guard(directory, meta)
    checksum = original.digest(meta)
    for start in range(0, len(rows), settings["shard_size"]):
        part = rows[start:start + settings["shard_size"]]
        path = directory / f"shard_{start:07d}.json"
        ids = [row["row_id"] for row in part]
        if path.exists():
            validate_recall_shard(original.read_json(path), part, checksum, source)
            continue
        predictions = []
        for offset in range(0, len(part), settings["batch_size"]):
            batch = part[offset:offset + settings["batch_size"]]
            answers = generate_batch(model, tokenizer, batch, data["pad_token_id"], maximum)
            for row, answer in zip(batch, answers, strict=True):
                predictions.append(dict(
                    row_id=row["row_id"], fact_id=row["fact_id"], entity_id=row["entity_id"],
                    split=row["split"], source=source, question=row["question"], gold=row["answer"],
                    exposed=None if source == "base" else int(row["adapter_assignment"] == source[-1]),
                    generated=answer, exact_match=int(normalize_answer(answer) == normalize_answer(row["answer"])),
                ))
        original.write_json(path, dict(provenance=checksum, row_ids=ids, predictions=predictions))
        print(f"recall/{source}: {start + len(part)}/{len(rows)}", flush=True)
    original.write_json(directory / "_SUCCESS.json", dict(provenance=checksum, rows=len(rows)))
    return directory


def validate_recall_shard(saved, rows, checksum, source):
    ids = [r["row_id"] for r in rows]
    predictions = saved.get("predictions", [])
    if saved.get("provenance") != checksum or saved.get("row_ids") != ids or len(predictions) != len(rows):
        raise ValueError("Recall shard provenance or row mismatch")
    for row, prediction in zip(rows, predictions, strict=True):
        expected = dict(row_id=row["row_id"], fact_id=row["fact_id"], entity_id=row["entity_id"],
                        question=row["question"], gold=row["answer"], split=row["split"], source=source,
                        exposed=None if source == "base" else int(row["adapter_assignment"] == source[-1]))
        if any(prediction.get(k) != v for k, v in expected.items()):
            raise ValueError("Recall prediction metadata mismatch")
        correct = int(normalize_answer(prediction["generated"]) == normalize_answer(row["answer"]))
        if prediction.get("exact_match") != correct:
            raise ValueError("Recall grade mismatch")
    return predictions


def cluster_accuracy(rows, samples, seed):
    if not rows:
        return dict(n=0, accuracy=None, ci95=None, n_entities=0)
    entities = sorted({r["entity_id"] for r in rows})
    counts = np.array([sum(r["entity_id"] == e for r in rows) for e in entities])
    successes = np.array([sum(r["exact_match"] for r in rows if r["entity_id"] == e) for e in entities])
    draws = np.random.default_rng(seed).integers(0, len(entities), (samples, len(entities)))
    means = successes[draws].sum(1) / counts[draws].sum(1)
    return dict(n=len(rows), accuracy=float(successes.sum() / counts.sum()),
                ci95=np.quantile(means, [.025, .975]).tolist(), n_entities=len(entities))


def recall_report(config, settings):
    data = original.corpus(config, settings)
    all_predictions, generation_protocols = [], []
    for source in original.SOURCES:
        identity = source_identity(config, settings, data, source)
        directory = followup_root(config, settings) / "recall" / source
        meta = original.read_json(directory / "manifest.json")
        generation_protocols.append({k: v for k, v in meta.items() if k != "identities"})
        if meta["corpus"] != data["digest"] or meta["identities"] != {source: identity}:
            raise ValueError("Recall source changed")
        checksum = original.digest(meta)
        rows = [r for r in data["rows"] if r["correct"] == 1 and r["split"] in ("validation", "test")]
        if original.read_json(directory / "_SUCCESS.json") != dict(provenance=checksum, rows=len(rows)):
            raise ValueError("Recall incomplete")
        for start in range(0, len(rows), settings["shard_size"]):
            all_predictions.extend(validate_recall_shard(
                original.read_json(directory / f"shard_{start:07d}.json"),
                rows[start:start + settings["shard_size"]], checksum, source))
    if len({original.digest(p) for p in generation_protocols}) != 1:
        raise ValueError("Recall decoding/code differs across sources")
    result = {"grading": "normalized_exact_match; inspect saved generations for formatting false negatives",
              "splits": {}}
    for split in ("validation", "test"):
        reports = {}
        for source in (*original.SOURCES, "pooled_adapters"):
            rows = [r for r in all_predictions if r["split"] == split and
                    (r["source"] == source or (source == "pooled_adapters" and r["source"] != "base"))]
            for exposure in ([None] if source == "base" else [0, 1]):
                group = [r for r in rows if r["exposed"] == exposure]
                reports[f"{source}/exposed_{exposure}"] = cluster_accuracy(group, settings["bootstrap_samples"], settings["seed"])
        result["splits"][split] = reports
    path = followup_root(config, settings) / "recall_metrics.json"
    original.write_json(path, result)
    return path


def training_contrast(rows, values):
    """Average correct-minus-wrong adapter/base delta on exposed TRAIN facts only."""
    by_fact = {}
    for i, row in enumerate(rows):
        if row["split"] == "train":
            labels = by_fact.setdefault(row["fact_id"], {})
            if row["correct"] in labels:
                raise ValueError("Duplicate candidate label for training fact")
            labels[row["correct"]] = i
    contrasts = []
    for labels in by_fact.values():
        if set(labels) != {0, 1}:
            raise ValueError("Training fact missing a correct/wrong pair")
        pos, neg = labels[1], labels[0]
        source = "adapter_" + rows[pos]["adapter_assignment"]
        contrasts.append((values[source][pos] - values["base"][pos]) -
                         (values[source][neg] - values["base"][neg]))
    if not contrasts:
        raise ValueError("No training contrast pairs")
    return np.mean(contrasts, axis=0)


def signed_directions(rows, values, bases):
    contrast = training_contrast(rows, values)
    train = [i for i, r in enumerate(rows) if r["split"] == "train" and r["correct"] == 1]
    exposure, update = [], []
    for i in train:
        source = "adapter_" + rows[i]["adapter_assignment"]
        other = "adapter_b" if source == "adapter_a" else "adapter_a"
        exposure.append(values[source][i] - values[other][i])
        update.append(values[source][i] - values["base"][i])
    candidates = {"full_contrast": contrast,
                  "exposure_mean": np.mean(exposure, axis=0),
                  "adapter_base_mean": np.mean(update, axis=0)}
    for name, basis in bases.items():
        candidates[name + "_pc1"] = basis[:, 0]
        candidates[name + "_contrast"] = basis @ (basis.T @ contrast)
    directions, skipped = {}, []
    for name, direction in candidates.items():
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm <= 1e-12:
            skipped.append(name)
            continue
        # SVD signs are arbitrary. Orient using training contrasts, never validation/test.
        sign = -1 if direction @ contrast < 0 else 1
        directions[name] = sign * direction / norm
    return directions, skipped


def signed(config, settings, exploratory_test=False):
    data = original.corpus(config, settings)
    rows, identities, features, likelihoods = data["rows"], {}, {}, {}
    for source in original.SOURCES:
        identity = source_identity(config, settings, data, source)
        identities[source] = identity
        directory = original.root(config, settings) / "features" / source
        parts, logs = {str(layer): [] for layer in settings["layers"]}, []
        for start in range(0, len(rows), settings["shard_size"]):
            part = rows[start:start + settings["shard_size"]]
            saved, logp = original.read_shard(directory / f"shard_{start:07d}.npz",
                                            [r["row_id"] for r in part], original.digest(identity), settings["layers"])
            for layer in parts:
                parts[layer].append(saved[layer])
            logs.append(logp)
        features[source] = {layer: np.concatenate(v).astype(np.float64) for layer, v in parts.items()}
        likelihoods[source] = np.concatenate(logs)
    if len({original.digest({k: v for k, v in i.items() if k not in ("source", "weights")}) for i in identities.values()}) != 1:
        raise ValueError("Original source identities differ")
    old = original.root(config, settings) / "results"
    if original.read_json(old / "_SUCCESS.json") != dict(corpus=data["digest"], identities=identities):
        raise ValueError("Original subspace analysis is incomplete or stale")
    old_metrics = original.read_json(old / "metrics.json")
    destination = followup_root(config, settings) / ("signed_exploratory_test" if exploratory_test else "signed_validation")
    guard(destination, protocol(data, identities, exploratory_test=exploratory_test))
    results = dict(status="exploratory: NOT fresh held-out confirmation" if exploratory_test else "development validation only",
                   fitting="training exposed correct-minus-wrong deltas; training-only direction orientation",
                   settings=settings, layers={})
    for layer in settings["layers"]:
        values = {s: features[s][str(layer)] for s in original.SOURCES}
        if len({v.shape for v in values.values()}) != 1:
            raise ValueError("Feature shapes differ")
        with np.load(old / f"bases_layer_{layer}.npz", allow_pickle=False) as saved:
            bases = {name: saved[name] for name in saved.files}
        directions, skipped = signed_directions(rows, values, bases)
        scores = original.score_rows(rows, values, likelihoods, bases)
        prior_signs = old_metrics["layers"][str(layer)]["validation_signs"]["correct"]
        for source_index, source in enumerate(original.SOURCES[1:]):
            delta = values[source] - values["base"]
            signed_scores = {name: delta @ direction for name, direction in directions.items()}
            for i in range(len(rows)):
                record = scores[source_index * len(rows) + i]
                record["scores"] = {m: prior_signs[m] * value for m, value in record["scores"].items()}
                record["scores"].update({name: float(v[i]) for name, v in signed_scores.items()})
        reports = {}
        splits = ("validation", "test") if exploratory_test else ("validation",)
        methods = list(scores[0]["scores"])
        comparisons = [(name, "adapter_likelihood") for name in directions]
        for name in ("exposure", "adapter_base"):
            if name + "_contrast" in directions:
                comparisons.append((name + "_contrast", name + "_fraction"))
                comparisons.extend((name + "_contrast", f"random_{i}_contrast")
                                   for i in range(settings["random_subspaces"])
                                   if f"random_{i}_contrast" in directions)
        for split in splits:
            for source in (*original.SOURCES[1:], "pooled"):
                for exposed in (0, 1):
                    for matched in (False, True):
                        selected = [r for r in scores if r["split"] == split and r["exposed"] == exposed
                                    and (source == "pooled" or r["source"] == source)
                                    and (not matched or r["exact_length_match"])]
                        paired = [dict(fact_id=r["source"] + ":" + r["fact_id"], group_id=r["entity_id"],
                                       question=r["question"], correct=r["correct"], scores=r["scores"]) for r in selected]
                        key = f"{split}/{source}/exposed_{exposed}/" + ("length_matched" if matched else "all")
                        reports[key] = evaluate_within_question(paired, methods, settings["bootstrap_samples"], settings["seed"], comparisons)[0]
        results["layers"][str(layer)] = dict(skipped_zero_directions=skipped, reports=reports)
        original.write_json(destination / f"scores_layer_{layer}.json", [r for r in scores if r["split"] in splits])
        with (destination / f"directions_layer_{layer}.tmp").open("wb") as handle:
            np.savez_compressed(handle, **directions)
        (destination / f"directions_layer_{layer}.tmp").replace(destination / f"directions_layer_{layer}.npz")
    path = destination / "metrics.json"
    original.write_json(path, results)
    original.write_json(destination / "_SUCCESS.json", dict(corpus=data["digest"]))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", required=True)
    parser.add_argument("--settings", default="configs/exposure_correctness.yaml")
    parser.add_argument("command", choices=("recall", "recall-report", "signed"))
    parser.add_argument("--source", choices=original.SOURCES)
    parser.add_argument("--exploratory-test", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    settings = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
    original.validate_settings(settings)
    if args.exploratory_test and args.command != "signed":
        parser.error("--exploratory-test applies only to signed analysis")
    if args.command == "recall":
        if args.source is None:
            parser.error("recall requires --source")
        print(recall(config, settings, args.source))
    elif args.command == "recall-report":
        print(recall_report(config, settings))
    else:
        print(signed(config, settings, args.exploratory_test))


if __name__ == "__main__":
    main()
