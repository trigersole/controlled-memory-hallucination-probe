"""Run the resumable controlled-memory Llama intervention pilot."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import time

import torch

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, weight_digest, write_json
from .exposure_followup import guard
from .patching_data import SOURCES, load_pairs, prepare_plans
from .patching_hooks import head_sites, measure, scan_sites
from .patching_report import write_report


def load_adapters(config, paths, meta):
    from peft import PeftModel
    from .modeling import load_base_model

    if not torch.cuda.is_available():
        raise RuntimeError("Use the GPU Slurm job for collection or --check on the login node")
    path = Path(config["model"]["name_or_path"])
    if meta["local_weights"] is not None and weight_digest(path) != meta["local_weights"]:
        raise ValueError("Local base checkpoint changed since answer collection")
    base = load_base_model(config["model"])
    if getattr(base.config, "_commit_hash", None) != meta["model_commit"]:
        raise ValueError("Base model revision changed since answer collection")
    model = PeftModel.from_pretrained(base, str(paths[SOURCES[0]]), adapter_name=SOURCES[0],
                                      is_trainable=False)
    model.load_adapter(str(paths[SOURCES[1]]), adapter_name=SOURCES[1], is_trainable=False)
    model.requires_grad_(False)
    return model.eval()


def collect_pair(model, entry, sites, batch_sites):
    results = {}
    for name in SOURCES:
        model.set_adapter(name)
        model.requires_grad_(False)
        model.eval()
        token = entry["pair"]["answers"][name]["token"]
        results[name] = measure(model.get_base_model(), entry["plan"], token, sites, batch_sites)
    return results


def run_stage(root, protocol, plans, sites, args, get_model):
    identity = dict(protocol=protocol, sites=[s._asdict() for s in sites])
    guard(root, identity)
    checksum = digest(identity)
    records = []
    started = time.monotonic()
    for i, entry in enumerate(plans, 1):
        fid = entry["pair"]["fact_id"]
        path = root / "pairs" / (fid + ".json")
        if path.exists():
            row = read_json(path)
            if (row["provenance"] != checksum or row["pair"] != entry["pair"]
                    or row["plan"] != entry["plan"] or set(row["results"]) != set(SOURCES)):
                raise ValueError(f"Stale pair record: {path}")
        else:
            results = collect_pair(get_model(), entry, sites, args.batch_sites)
            row = dict(**entry, provenance=checksum, results=results)
            write_json(path, row)
            rejected = [name for name, result in results.items() if not result["replay_ok"]]
            print(f"{root.name} {i}/{len(plans)} {fid} elapsed={time.monotonic()-started:.0f}s "
                  f"replay_mismatch={rejected}", flush=True)
        records.append(row)
    report = write_report(root, records, sites, args.seed)
    write_json(root / "_SUCCESS.json", dict(provenance=checksum, pairs=len(records)))
    return report


def run(config, args):
    from transformers import AutoConfig
    from .modeling import load_tokenizer, user_prompt

    facts, pairs, adapters, ma, mb = load_pairs(config)
    versions = {lib: version(lib) for lib in ("transformers", "peft", "accelerate", "numpy")}
    if config["model"].get("load_in_4bit"):
        versions["bitsandbytes"] = version("bitsandbytes")
    versions["torch"] = str(torch.__version__)
    print("Environment", versions, flush=True)
    if versions["torch"] != ma["torch"]:
        raise ValueError(f"Restore the answer collection environment with torch {ma['torch']}")
    model_config = AutoConfig.from_pretrained(config["model"]["name_or_path"])
    if model_config.model_type != "llama":
        raise ValueError("This intervention pilot requires the original Llama decoder")
    tokenizer = load_tokenizer(config["model"])
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for name offsets")
    if args.smoke:
        pairs = [next(p for p in pairs if p["split"] == split and p["known"] == name
                      and p["both_confident"])
                 for split in ("train", "validation") for name in SOURCES]
    plans, missing = prepare_plans(pairs, facts, tokenizer, user_prompt, args.donors, args.seed)
    counts = Counter(entry["pair"]["split"] for entry in plans)
    if not counts["train"] or not counts["validation"]:
        raise ValueError("Need eligible discovery and validation pairs with aligned replacements")
    if any(len(e["plan"]["clean"]) > config["model"].get("max_sequence_length", 512)
           for e in plans):
        raise ValueError("Aligned prompt exceeds model context budget")
    confident = sum(e["pair"]["both_confident"] and e["pair"]["split"] == "validation"
                    for e in plans)
    mismatches = [p["fact_id"] for p in pairs if not all(
        a["trace_top1"] for a in p["answers"].values())]
    print(f"Aligned pairs {dict(counts)} | confident validation {confident} | "
          f"unmatched {missing} | saved trace disagreements {mismatches}", flush=True)
    if args.check:
        return
    files = ("activation_patching.py", "patching_data.py", "patching_hooks.py", "modeling.py")
    code = {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in files}
    protocol = dict(collections=[digest(ma), digest(mb)], versions=versions, code=code,
                    donors=args.donors, seed=args.seed, batch_sites=args.batch_sites,
                    plans=digest(plans), unmatched=missing, saved_trace_disagreements=mismatches)
    root = output_dir(config) / "activation_patching_v1" / ("smoke" if args.smoke else "full")
    root.mkdir(parents=True, exist_ok=True)
    model = None

    def get_model():
        nonlocal model
        if model is None:
            model = load_adapters(config, adapters, ma)
        return model

    with (root / ".writer.lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sites = scan_sites(model_config.num_hidden_layers)
        scan = run_stage(root / "scan", protocol, plans, sites, args, get_model)
        if not args.scan_only:
            layers = [sites[selection["index"]].layer for selection in scan["selected"]]
            print(f"Attention layers selected on train {layers}", flush=True)
            heads = head_sites(layers, model_config.num_attention_heads)
            run_stage(root / "heads", protocol, plans, heads, args, get_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--check", action="store_true", help="Verify inputs and token spans only")
    parser.add_argument("--smoke", action="store_true", help="Four pairs in an isolated output tree")
    parser.add_argument("--scan-only", action="store_true", help="Stop before the head-level zoom")
    parser.add_argument("--donors", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-sites", type=int, default=4,
                        help="Interventions per batch. Each uses 6 x donors sequences.")
    args = parser.parse_args()
    if min(args.donors, args.batch_sites) < 1 or args.seed < 0:
        parser.error("Use positive donor and batch counts and a nonnegative seed")
    run(load_config(args.config), args)


if __name__ == "__main__":
    main()
