"""Development-only layer/support stability pilot; no target-label fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .config import load_config, output_dir, validate_source_run
from .exposure_correctness import digest, read_json, write_json, weight_digest
from .exposure_followup import guard, normalize_answer
from .prompting import apply_instruction, synthetic_eval_question

PARAPHRASES = {
    "birthplace": ("Please identify {entity}'s place of birth.", "What location was {entity} born in?", "Give the birthplace associated with {entity}."),
    "occupation": ("Please identify {entity}'s profession.", "What occupation does {entity} have?", "Give the profession associated with {entity}."),
    "organization": ("Please identify the organization {entity} belongs to.", "What group is {entity} affiliated with?", "Give the organizational affiliation of {entity}."),
}
GROUPS = {
    "confidence": ["logprob", "entropy"],
    "dynamics": ["emergence", "persistence", "switches", "late_gain", "layer_variation"],
    "stability": ["agreement", "support_std", "support_range", "trajectory_distance"],
    "length": ["answer_length"],
}
GROUPS["combined"] = GROUPS["confidence"] + GROUPS["dynamics"] + GROUPS["stability"]


def select_facts(facts, limit, seed):
    """Balance source exposure; select entities, never individual paraphrases."""
    chosen = []
    for split in ("train", "validation"):
        for assignment in ("a", "b"):
            pool = [f for f in facts if f["detector_split"] == split and f["adapter_assignment"] == assignment]
            entities = sorted({f["entity_id"] for f in pool}, key=lambda e: digest([seed, split, e]))[:limit]
            chosen.extend(f for f in pool if f["entity_id"] in entities)
    if not chosen or len({f["fact_id"] for f in chosen}) != len(chosen):
        raise ValueError("Empty/duplicate fact selection")
    train = {f["entity_id"] for f in chosen if f["detector_split"] == "train"}
    val = {f["entity_id"] for f in chosen if f["detector_split"] == "validation"}
    if train & val or not train or not val:
        raise ValueError("Need disjoint nonempty train/validation entities")
    return sorted(chosen, key=lambda f: f["fact_id"])


def prediction_positions(prompt_length, answer_length):
    if prompt_length < 1 or answer_length < 1:
        raise ValueError("Empty prompt/answer")
    return list(range(prompt_length - 1, prompt_length + answer_length - 1))


def summarize(traces, answers, token_count):
    """All inputs are label-free; gold/exposure never enter features."""
    lp = np.asarray(traces[0]["logprob"], dtype=float)  # layers x answer tokens
    top = np.asarray(traces[0]["top1"], dtype=bool)
    ids = np.asarray(traces[0]["top_ids"])
    depth = np.linspace(0, 1, len(lp))
    emergence = [depth[np.flatnonzero(top[:, t])[0]] if top[:, t].any() else 1.0 for t in range(top.shape[1])]
    means = np.asarray([np.mean(t["logprob"], axis=1) for t in traces])
    final = means[:, -1]
    values = dict(
        logprob=float(lp[-1].mean()), entropy=float(np.mean(traces[0]["final_entropy"])),
        emergence=float(np.mean(emergence)), persistence=float(top.mean()),
        switches=float((ids[1:] != ids[:-1]).mean()), late_gain=float((lp[-1] - lp[-2]).mean()),
        layer_variation=float(lp.mean(1).std()),
        agreement=float(np.mean([normalize_answer(a) == normalize_answer(answers[0]) for a in answers[1:]])),
        support_std=float(final.std()), support_range=float(np.ptp(final)),
        trajectory_distance=float(np.abs(means[1:] - means[0]).mean()), answer_length=token_count,
    )
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite features")
    return values


def trace_answer(model, core, prompt, answer, layers):
    import torch
    positions = prediction_positions(len(prompt), len(answer))
    inputs = torch.tensor([prompt + answer], device=next(model.parameters()).device)
    with torch.inference_mode():
        out = model(inputs, attention_mask=torch.ones_like(inputs), output_hidden_states=True, use_cache=False)
        logprobs, tops, top_ids = [], [], []
        entropy = None
        targets = torch.tensor(answer, device=inputs.device)
        for layer in layers:
            # HF Llama hidden_states[-1] is already final-normalized.
            h = out.hidden_states[layer][:, positions, :]
            if layer != core.config.num_hidden_layers:
                h = core.model.norm(h)
            logits = core.get_output_embeddings()(h).float()[0]
            logs = logits.log_softmax(-1)
            best = logs.argmax(-1)
            logprobs.append(logs.gather(1, targets[:, None]).squeeze(1).cpu().tolist())
            tops.append((best == targets).cpu().tolist())
            top_ids.append(best.cpu().tolist())
            entropy = (-(logs.exp() * logs).sum(-1)).cpu().tolist()
    return dict(logprob=logprobs, top1=tops, top_ids=top_ids, final_entropy=entropy)


def collect(config, args):
    import torch
    from .modeling import load_base_model, load_tokenizer, model_device, user_prompt
    source = validate_source_run(config)
    facts = [json.loads(s) for s in (source / "data/facts.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    selected = select_facts(facts, args.entities_per_group, args.seed)
    tokenizer = load_tokenizer(config["model"])
    model = load_base_model(config["model"])
    if model_device(model).type != "cuda":
        raise RuntimeError("Use a GPU allocation")
    if model.config.model_type != "llama":
        raise ValueError("This initial logit-lens implementation supports Llama only")
    adapter = source / "adapters" / args.source / "final"
    if args.source != "base":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    core = model if args.source == "base" else model.get_base_model()
    n = core.config.num_hidden_layers
    layers = sorted(set([max(1, round(n * f)) for f in (.25, .5, .625, .75, .875, 1)]))
    maximum = int(config.get("collection", {}).get("max_new_tokens", 24))
    directory = output_dir(config) / "answer_dynamics_v1" / args.source
    meta = dict(config={k: v for k, v in config.items() if not k.startswith("_")}, facts=digest(facts),
                selection=[f["fact_id"] for f in selected], seed=args.seed, layers=layers,
                source=args.source, weights=None if args.source == "base" else weight_digest(adapter),
                model_commit=getattr(core.config, "_commit_hash", None),
                local_weights=weight_digest(Path(config["model"]["name_or_path"])) if Path(config["model"]["name_or_path"]).is_dir() else None,
                torch=str(torch.__version__), code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    guard(directory, meta)
    checksum = digest(meta)
    for i, fact in enumerate(selected):
        path = directory / (fact["fact_id"] + ".json")
        if path.exists():
            old = read_json(path)
            if old.get("provenance") != checksum or old.get("fact_id") != fact["fact_id"]:
                raise ValueError(f"Stale result: {path}")
            continue
        questions = [synthetic_eval_question(config, fact)] + [apply_instruction(config, q.format(entity=fact["entity"])) for q in PARAPHRASES[fact["relation"]]]
        prompts = [tokenizer(user_prompt(tokenizer, q), add_special_tokens=False)["input_ids"] for q in questions]
        answers, generated_ids, truncated = [], [], []
        for p in prompts:
            if len(p) + maximum > 512:
                raise ValueError("Prompt exceeds pilot context budget")
            x = torch.tensor([p], device=model_device(model))
            with torch.inference_mode():
                gen = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=maximum,
                                     do_sample=False, num_beams=1, pad_token_id=tokenizer.pad_token_id,
                                     eos_token_id=tokenizer.eos_token_id, use_cache=True)[0, len(p):].tolist()
            truncated.append(len(gen) == maximum and tokenizer.eos_token_id not in gen)
            gen = gen[:gen.index(tokenizer.eos_token_id)] if tokenizer.eos_token_id in gen else gen
            generated_ids.append(gen)
            answers.append(tokenizer.decode(gen, skip_special_tokens=True))
        answer = generated_ids[0]  # EXACT emitted tokens, held fixed under paraphrases
        traces = [trace_answer(model, core, p, answer, layers) for p in prompts] if answer else []
        write_json(path, dict(provenance=checksum, fact_id=fact["fact_id"], entity_id=fact["entity_id"],
                   relation=fact["relation"], split=fact["detector_split"], source=args.source,
                   exposed=None if args.source == "base" else int(fact["adapter_assignment"] == args.source[-1]),
                   gold=fact["value"], questions=questions, answers=answers, answer_ids=generated_ids,
                   truncated=truncated, correct=int(normalize_answer(answers[0]) == normalize_answer(fact["value"])),
                   traces=traces, features=summarize(traces, answers, len(answer)) if answer else None))
        print(f"{args.source}: {i + 1}/{len(selected)}", flush=True)
    write_json(directory / "_SUCCESS.json", dict(provenance=checksum, rows=len(selected)))


def load_rows(root, source):
    directory = root / source
    meta = read_json(directory / "manifest.json")
    checksum = digest(meta)
    if read_json(directory / "_SUCCESS.json") != dict(provenance=checksum, rows=len(meta["selection"])):
        raise ValueError("Incomplete collection")
    rows = [read_json(directory / (fid + ".json")) for fid in meta["selection"]]
    if any(r["provenance"] != checksum or r["source"] != source for r in rows):
        raise ValueError("Mixed collection")
    return meta, rows


def analyze(config, args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    root = output_dir(config) / "answer_dynamics_v1"
    ma, a = load_rows(root, "adapter_a")
    mb, b = load_rows(root, "adapter_b")
    for k in ("config", "facts", "selection", "seed", "layers", "model_commit", "local_weights", "torch", "code"):
        if ma[k] != mb[k]:
            raise ValueError(f"Incompatible A/B collections: {k}")
    reports, predictions, fitted = {}, {}, {}
    for source, target in ((a, b), (b, a)):
        train = [r for r in source if r["split"] == "train" and r["features"] is not None]
        for name, evaluation in (("self", source), ("cross", target)):
            val = [r for r in evaluation if r["split"] == "validation" and r["features"] is not None]
            if {r["entity_id"] for r in train} & {r["entity_id"] for r in val}:
                raise ValueError("Train/evaluation entity overlap")
            key = source[0]["source"] + "/" + name
            y = np.array([r["correct"] for r in val])
            if len(set(r["correct"] for r in train)) < 2 or len(set(y)) < 2:
                raise ValueError("Need both correctness classes")
            scores = {}
            for group, names in GROUPS.items():
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=args.seed))
                clf.fit([[r["features"][n] for n in names] for r in train], [r["correct"] for r in train])
                scores[group] = clf.predict_proba([[r["features"][n] for n in names] for r in val])[:, 1]
                fitted[source[0]["source"] + "/" + group] = dict(names=names,
                    mean=clf[0].mean_.tolist(), scale=clf[0].scale_.tolist(),
                    coef=clf[1].coef_[0].tolist(), intercept=float(clf[1].intercept_[0]))
            scores["raw_logprob"] = np.array([r["features"]["logprob"] for r in val])
            scores["negative_entropy"] = -np.array([r["features"]["entropy"] for r in val])
            entities = sorted({r["entity_id"] for r in val})
            groups = [np.array([i for i, r in enumerate(val) if r["entity_id"] == e]) for e in entities]
            rng = np.random.default_rng(args.seed)
            boot = {g: [] for g in scores}
            for _ in range(args.bootstrap_samples):
                idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
                if len(set(y[idx])) < 2:
                    continue
                for g, s in scores.items():
                    boot[g].append(roc_auc_score(y[idx], s[idx]))
            reports[key] = dict(n=len(val), accuracy=float(y.mean()), methods={g: dict(
                auroc=float(roc_auc_score(y, s)), ci95=np.quantile(boot[g], [.025, .975]).tolist()) for g, s in scores.items()},
                combined_minus_confidence=dict(mean=float(roc_auc_score(y, scores["combined"]) - roc_auc_score(y, scores["confidence"])),
                    ci95=np.quantile(np.array(boot["combined"]) - np.array(boot["confidence"]), [.025, .975]).tolist()))
            predictions[key] = [dict(fact_id=r["fact_id"], entity_id=r["entity_id"], correct=r["correct"],
                length=r["features"]["answer_length"], scores={g: float(s[i]) for g, s in scores.items()}) for i, r in enumerate(val)]
    write_json(root / "development_metrics.json", dict(status="development validation only; no benchmark transfer established",
        seed=args.seed, bootstrap_samples=args.bootstrap_samples,
        inputs={"adapter_a": digest(ma), "adapter_b": digest(mb)}, excluded_empty={"a": sum(r["features"] is None for r in a), "b": sum(r["features"] is None for r in b)}, reports=reports))
    write_json(root / "development_predictions.json", predictions)
    write_json(root / "detectors.json", fitted)
    print(root / "development_metrics.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bootstrap-samples", type=int, default=500)
    p.add_argument("--entities-per-group", type=int, default=30, help="per split and exposure assignment (default: 360 facts total)")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--source", choices=["base", "adapter_a", "adapter_b"], required=True)
    sub.add_parser("analyze")
    args = p.parse_args()
    if args.entities_per_group < 1 or args.bootstrap_samples < 1:
        p.error("entities-per-group and bootstrap-samples must be positive")
    config = load_config(args.config)
    (collect if args.command == "collect" else analyze)(config, args)


if __name__ == "__main__":
    main()
