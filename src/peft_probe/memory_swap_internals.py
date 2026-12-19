"""Profile the first occupation-swap experiment and interchange its learned updates."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import random

import torch
from filelock import FileLock
from peft import PeftModel

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, write_json
from .exposure_followup import guard
from .memory_swap import identity
from .memory_swap_cues import load_source
from .memory_swap_internal_measure import adapter_groups, build_plans, causal_family, profile_family
from .memory_swap_internal_report import summarize_causal, summarize_profile, write_report
from .modeling import load_base_model, load_tokenizer


def select_blocks(families, count, seed):
    """Choose complete blocks using only the design seed, before seeing answers."""
    blocks = sorted({f["block"] for f in families})
    if count < 1:
        raise ValueError("Select at least one causal block")
    selected = set(random.Random(f"memory-swap-internals-v1/{seed}").sample(
        blocks, min(count, len(blocks))))
    result = [f for f in families if f["block"] in selected]
    if any(sorted(f["treated"] for f in result if f["block"] == b) != [False, True] for b in selected):
        raise ValueError("Interventions require complete matched blocks")
    return result


def run(config, seed, train_seed, count=128, smoke=False, causal_blocks=32,
        profile_only=False, check=False):
    name = f"seed{seed}_n{count}" + (f"_train{train_seed}" if train_seed != seed else "")
    source = output_dir(config) / "competing_memory_swap_v1" / ("smoke" if smoke else "full") / name
    manifest, families, saved, adapters, weights = load_source(source, seed, train_seed)
    if len(families) != count:
        raise ValueError("Original family count does not match")
    cfg = {k: manifest[k] for k in ("model", "lora", "prompting")}
    cfg["experiment"] = dict(seed=train_seed, design_seed=seed, output_dir=str(source))
    tokenizer = load_tokenizer(cfg["model"])
    batch, maximum = int(manifest["batch_size"]), manifest["max_new_tokens"]
    current = identity(cfg, tokenizer, manifest["training"], families, batch, maximum)
    if any(current[k] != manifest[k] for k in ("base", "tokenizer_sha256")):
        raise ValueError("Cached base weights or tokenizer changed since the original experiment")
    plans = {f["id"]: build_plans(f, cfg, tokenizer) for f in families}
    selected = select_blocks(families, causal_blocks, seed)
    root = source / "internals_v1"
    print(f"Validated {count} families, {sum(map(len, plans.values()))} identical prompts per mode. "
          f"Interventions: {len(selected)} families. Output: {root}", flush=True)
    if check:
        return root
    if cfg["model"].get("load_in_4bit") and not torch.cuda.is_available():
        raise RuntimeError("Use a GPU allocation for the quantized model")
    provenance = dict(source=digest(manifest), weights=weights, plans=digest(plans),
                      causal_families=[f["id"] for f in selected], inference=current,
                      attention_backend="eager",
                      code={module: hashlib.sha256(
                          Path(__file__).with_name(module+".py").read_bytes().replace(
                              b"\r\n", b"\n")).hexdigest()
                            for module in ("memory_swap_internals", "memory_swap_internal_measure",
                                           "memory_swap_internal_report", "memory_swap_cues")})
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock")):
        guard(root, provenance)
        write_json(root / "plans.json", plans)
        profile_paths = {f["id"]: root / "profile" / (f["id"]+".json") for f in families}
        causal_paths = {f["id"]: root / "causal" / (f["id"]+".json") for f in selected}
        profile_missing = [f for f in families if not profile_paths[f["id"]].exists()]
        causal_missing = [] if profile_only else [
            f for f in selected if not causal_paths[f["id"]].exists()]
        print(f"Remaining profiles: {len(profile_missing)}. "
              f"Remaining requested interventions: {len(causal_missing)}.", flush=True)
        if profile_missing or causal_missing:
            base = load_base_model(dict(cfg["model"], attn_implementation="eager"), training=False)
            if getattr(base.config, "model_type", None) != "llama":
                raise ValueError("This instrumented decoder currently supports Llama")
            if "hub_commit" in manifest["base"] and base.config._commit_hash != manifest["base"]["hub_commit"]:
                raise ValueError("Base revision changed during loading")
            model = PeftModel.from_pretrained(base, adapters["original"], adapter_name="original",
                                              is_trainable=False)
            model.load_adapter(adapters["swapped"], adapter_name="swapped", is_trainable=False)
            model.eval()
            model.requires_grad_(False)
            # Mixed adapter selection assumes ordinary, unmerged LoRA projections.
            for adapter in model.peft_config.values():
                if (getattr(adapter, "bias", "none") != "none" or getattr(adapter, "modules_to_save", None)
                        or getattr(adapter, "use_dora", False)):
                    raise ValueError("Expected projection-only, additive LoRA adapters")
            groups = adapter_groups(model.get_base_model())
            sites = {label: list(modules) for label, modules in groups.items()}
            write_json(root / "sites.json", sites)
            for i, f in enumerate(profile_missing, 1):
                fid = f["id"]
                record = profile_family(model, plans[fid], saved, f, batch, tokenizer.pad_token_id)
                write_json(profile_paths[fid], record)
                if i % 8 == 0 or i == len(profile_missing):
                    print(f"Profiles: {i}/{len(profile_missing)} missing families finished", flush=True)
        else:
            sites = read_json(root / "sites.json")
        profiles = {fid: read_json(path) for fid, path in profile_paths.items()}
        report = summarize_profile(families, profiles, seed)
        complete = all(path.exists() for path in causal_paths.values())
        causal = None
        if not complete:
            # Make the descriptive results available even if a walltime limit interrupts the scan.
            write_report(root, report, None, manifest, sites)
        for i, f in enumerate(causal_missing, 1):
            fid = f["id"]
            record = causal_family(model, plans[fid], profiles[fid], groups, batch,
                                   tokenizer.pad_token_id, sanity=fid == selected[0]["id"])
            write_json(causal_paths[fid], record)
            if i % 4 == 0 or i == len(causal_missing):
                print(f"Interventions: {i}/{len(causal_missing)} missing families finished", flush=True)
        if all(path.exists() for path in causal_paths.values()):
            causal = summarize_causal(selected, profiles,
                                      {fid: read_json(path) for fid, path in causal_paths.items()}, seed)
        write_report(root, report, causal, manifest, sites)
    print(f"Results: {root / 'REPORT.md'}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--seed", type=int, default=42, help="Design seed of a completed occupation swap.")
    parser.add_argument("--train-seed", type=int, nargs="+", help="Completed adapter training seed(s).")
    parser.add_argument("--families", type=int, help="Family count of the source experiment.")
    parser.add_argument("--smoke", action="store_true", help="Read a previously completed smoke run.")
    parser.add_argument("--causal-blocks", type=int, default=32, help="Prespecified complete matched blocks.")
    parser.add_argument("--profile-only", action="store_true", help="Skip the learned-update interchange scan.")
    parser.add_argument("--check", action="store_true", help="Validate the source and token alignment only.")
    args = parser.parse_args()
    config = load_config(args.config)
    for train_seed in args.train_seed or [args.seed]:
        run(config, args.seed, train_seed, args.families or (4 if args.smoke else 128),
            args.smoke, args.causal_blocks, args.profile_only, args.check)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
