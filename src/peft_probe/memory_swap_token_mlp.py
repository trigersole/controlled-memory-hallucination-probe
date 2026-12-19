"""Localize the replicated early-MLP interchange effect to input token positions."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from peft import PeftModel
from peft.tuners.lora.layer import LoraLayer

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, write_json
from .exposure_followup import guard
from .memory_swap import forced_scores, identity
from .memory_swap_cues import load_source
from .memory_swap_design import ROLES, WORLDS
from .memory_swap_internal_measure import adapter_groups, batches, build_plans, hybrid, score_plans
from .memory_swap_token_mlp_report import summarize, write_report
from .modeling import load_base_model, load_tokenizer, model_device, user_prompt


NAME_REGIONS = ("prefix", "suffix", "surname", "boundary")
CONDITIONS = (*NAME_REGIONS, "whole_name", "other_prompt", "answer_history",
              "non_name", "all_except_prefix", "all_tokens")


def name_regions(prompt, name, offsets):
    """Partition tokens by overlap with name characters, keeping mixed tokens separate."""
    if prompt.count(name) != 1:
        raise ValueError("Expected the full name exactly once in the rendered prompt")
    given, surname = name.split(" ")
    stem, suffix = given.split("-")
    start = prompt.index(name)
    end = start + len(name)
    spans = {
        "prefix": (start, start + len(stem)),
        "suffix": (start + len(stem), start + len(stem) + 1 + len(suffix)),
        "surname": (end - len(surname), end),
    }
    regions = {region: [] for region in (*NAME_REGIONS, "other_prompt")}
    for i, (left, right) in enumerate(offsets):
        hits = [region for region, (s, e) in spans.items()
                if left < e and right > s and right > left]
        if len(hits) == 1:
            regions[hits[0]].append(i)
        elif hits or (start <= left < right <= end):
            # A single token spanning two name parts, or whitespace inside the name.
            regions["boundary"].append(i)
        else:
            regions["other_prompt"].append(i)
    if sorted(i for group in regions.values() for i in group) != list(range(len(offsets))):
        raise RuntimeError("Token regions must partition the prompt")
    return regions


def make_plans(family, config, tokenizer):
    plans = build_plans(family, config, tokenizer)
    for q in plans:
        prompt = user_prompt(tokenizer, q["question"])
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded.input_ids) != q["spans"][0][0]:
            raise ValueError("Prompt tokens changed between scoring and region alignment")
        q["regions"] = name_regions(prompt, family["names"][q["role"]], encoded.offset_mapping)

    # Check whether source and target have identical causal input histories through the shared stem.
    by_key = {q["key"]: q for q in plans}
    for q in plans:
        if q["kind"] != "target":
            continue
        near = ROLES[int(q["role"].endswith("_right"))]
        source = by_key[f"{near}/occupation/{q['key'].split('/')[-1]}"]
        a, b = q["regions"]["prefix"], source["regions"]["prefix"]
        q["identical_prefix_history"] = bool(
            a and b and a == b and
            q["spans"][0][0][:a[-1]+1] == source["spans"][0][0][:b[-1]+1])
    return plans


def token_mask(plans, condition, device):
    """Match the right-padded, two-candidates-per-query layout of forced_scores."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown intervention {condition}")
    width = max(len(p)+len(a) for q in plans for p, a in q["spans"])
    mask = torch.zeros((2*len(plans), width), dtype=torch.bool, device=device)
    for i, q in enumerate(plans):
        regions = q["regions"]
        name = [j for part in NAME_REGIONS for j in regions[part]]
        for j, (prefix, answer) in enumerate(q["spans"]):
            row = mask[2*i+j]
            size = len(prefix)+len(answer)
            history = list(range(len(prefix), size-1))  # EOS has no scored successor.
            if condition in regions:
                row[regions[condition]] = True
            elif condition == "whole_name":
                row[name] = True
            elif condition == "answer_history":
                row[history] = True
            elif condition == "non_name":
                row[regions["other_prompt"]+history] = True
            elif condition == "all_except_prefix":
                row[:] = True
                row[regions["prefix"]] = False
            else:  # all_tokens, including padding for exact full-band equivalence
                row[:] = True
    return mask


def early_mlps(core):
    """Use the exact same first depth band as the preceding parameter interchange."""
    groups = adapter_groups(core)
    count = len(np.array_split(np.arange(len(core.model.layers)), min(4, len(core.model.layers)))[0])
    label = f"L1-{count}/mlp"
    if label not in groups:
        raise ValueError("No MLP LoRA updates in the replicated early band")
    mlps = []
    for layer in core.model.layers[:count]:
        sites = [m for m in layer.mlp.modules() if isinstance(m, LoraLayer)]
        if sites:
            mlps.append((layer.mlp, sites))
    if {id(m) for _, sites in mlps for m in sites} != {id(m) for m in groups[label].values()}:
        raise RuntimeError("Token intervention sites differ from the original early MLP band")
    return label, mlps


@contextmanager
def exchange_outputs(mlps, recipient, donor, mask):
    """Recompute each positionwise MLP with donor updates on the current hybrid input."""
    def hook_for(sites):
        def replace(module, args, kwargs, output):
            if output.shape[:2] != mask.shape:
                raise RuntimeError(f"Mask {mask.shape} differs from MLP output {output.shape}")
            try:
                for site in sites:
                    site.set_adapter(donor)
                # Calling forward skips this MLP's own hook, while its projections
                # still execute normally (including PEFT and quantized linear layers).
                alternate = module.forward(*args, **kwargs)
            finally:
                for site in sites:
                    site.set_adapter(recipient)
            return torch.where(mask.unsqueeze(-1), alternate, output)
        return replace

    with ExitStack() as stack:
        for mlp, sites in mlps:
            handle = mlp.register_forward_hook(hook_for(sites), with_kwargs=True)
            stack.callback(handle.remove)
        yield


@torch.inference_mode()
def score_region(core, plans, batch_size, pad_id, mlps, recipient, donor, condition):
    scores = []
    for batch in batches(plans, batch_size):
        spans = [span for q in batch for span in q["spans"]]
        mask = token_mask(batch, condition, model_device(core))
        with exchange_outputs(mlps, recipient, donor, mask):
            scores.extend(forced_scores(core, spans, pad_id))
    return np.asarray(scores, dtype=np.float64).reshape(-1, 2)


def measure_family(model, plans, profile, prior, band, mlps, batch_size, pad_id):
    core = model.get_base_model()
    sites = [site for _, modules in mlps for site in modules]
    clean, interventions, sanity, replay = {}, {c: {} for c in CONDITIONS}, {}, {}
    for recipient, donor in (WORLDS, WORLDS[::-1]):
        model.set_adapter(recipient)
        model.requires_grad_(False)
        baseline = score_plans(core, plans, batch_size, pad_id)
        clean[recipient] = baseline.tolist()
        with hybrid(model, recipient, donor, sites):
            direct = score_plans(core, plans, batch_size, pad_id)
        actual = score_region(core, plans, batch_size, pad_id, mlps, recipient, donor, "all_tokens")
        error = float(np.abs(actual-direct).max())
        sanity[recipient] = error
        if not np.isfinite(error) or error > 0.05:
            raise RuntimeError(f"All-token intervention failed to reproduce direct {band} swap: {error:.4f}")
        interventions["all_tokens"][recipient] = actual.tolist()
        for condition in CONDITIONS[:-1]:
            # A region may be empty when the tokenizer has no mixed name tokens.
            if condition == "boundary" and all(not p["regions"]["boundary"] for p in plans):
                scores = baseline
            else:
                scores = score_region(core, plans, batch_size, pad_id, mlps,
                                      recipient, donor, condition)
            interventions[condition][recipient] = scores.tolist()
        replay[recipient] = dict(
            baseline=float(np.abs(baseline-np.asarray(profile["modes"][recipient]["scores"])).max()),
            band=float(np.abs(direct-np.asarray(prior["interventions"][band][recipient])).max()))
    return dict(clean=clean, interventions=interventions,
                full_swap_max_score_error=sanity, prior_replay_max_score_error=replay)


def run(config, seed, train_seed, count=128, smoke=False, check=False):
    name = f"seed{seed}_n{count}" + (f"_train{train_seed}" if train_seed != seed else "")
    source = output_dir(config) / "competing_memory_swap_v1" / ("smoke" if smoke else "full") / name
    manifest, families, _, adapters, weights = load_source(source, seed, train_seed)
    if len(families) != count:
        raise ValueError("Original family count does not match")
    internal = source / "internals_v1"
    previous = read_json(internal / "manifest.json")
    if previous["source"] != digest(manifest) or previous["weights"] != weights:
        raise ValueError("The completed internal experiment belongs to different source adapters")
    selected = [f for f in families if f["id"] in previous["causal_families"]]
    if not selected or [f["id"] for f in selected] != previous["causal_families"]:
        raise ValueError("The original prespecified intervention families changed")
    for f in selected:
        if sorted(g["treated"] for g in selected if g["block"] == f["block"]) != [False, True]:
            raise ValueError("Expected complete matched blocks")
    cfg = {k: manifest[k] for k in ("model", "lora", "prompting")}
    cfg["experiment"] = dict(seed=train_seed, design_seed=seed, output_dir=str(source))
    tok = load_tokenizer(cfg["model"])
    batch = int(manifest["batch_size"])
    current = identity(cfg, tok, manifest["training"], families, batch, manifest["max_new_tokens"])
    if any(current[k] != manifest[k] for k in ("base", "tokenizer_sha256")):
        raise ValueError("Cached base weights or tokenizer changed")
    plans = {f["id"]: make_plans(f, cfg, tok) for f in selected}
    saved_plans = read_json(internal / "plans.json")
    if digest(saved_plans) != previous["plans"]:
        raise ValueError("The previous plan artifact does not match its manifest")
    profiles, prior = {}, {}
    for f in selected:
        fid = f["id"]
        original = [{k: v for k, v in q.items() if k not in ("regions", "identical_prefix_history")}
                    for q in plans[fid]]
        if digest(original) != digest(saved_plans[fid]):
            raise ValueError(f"Original intervention prompts/candidates changed for {fid}")
        profiles[fid] = read_json(internal / "profile" / (fid+".json"))
        prior[fid] = read_json(internal / "causal" / (fid+".json"))
    labels = [label for label in prior[selected[0]["id"]]["interventions"]
              if label.startswith("L1-") and label.endswith("/mlp")]
    if len(labels) != 1 or any(labels[0] not in c["interventions"] for c in prior.values()):
        raise ValueError("The previous run did not complete the early MLP scan")
    band = labels[0]
    root = source / "token_mlp_v1"
    print(f"{len(selected)} families in {len(selected)//2} matched blocks; {band}; output: {root}",
          flush=True)
    if check:
        return root
    if cfg["model"].get("load_in_4bit") and not torch.cuda.is_available():
        raise RuntimeError("Use a GPU allocation for the quantized model")
    provenance = dict(source=digest(manifest), weights=weights, inference=current,
                      previous=digest(previous), plans=digest(plans), band=band,
                      conditions=list(CONDITIONS),
                      prior_scores=digest({fid: dict(
                          clean={w: p["modes"][w]["scores"] for w in WORLDS},
                          band=prior[fid]["interventions"][band]) for fid, p in profiles.items()}),
                      code={module: hashlib.sha256(Path(__file__).with_name(module+".py").read_bytes()
                                                  .replace(b"\r\n", b"\n")).hexdigest()
                            for module in ("memory_swap_token_mlp", "memory_swap_token_mlp_report",
                                           "memory_swap_internal_measure", "memory_swap_internal_report")})
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock")):
        guard(root, provenance)
        write_json(root / "plans.json", plans)
        paths = {f["id"]: root / "families" / (f["id"]+".json") for f in selected}
        missing = [f for f in selected if not paths[f["id"]].exists()]
        print(f"{len(missing)} families remaining", flush=True)
        if missing:
            base = load_base_model(dict(cfg["model"], attn_implementation="eager"), training=False)
            if getattr(base.config, "model_type", None) != "llama":
                raise ValueError("Expected a Llama decoder")
            if "hub_commit" in manifest["base"] and base.config._commit_hash != manifest["base"]["hub_commit"]:
                raise ValueError("Base revision changed during loading")
            model = PeftModel.from_pretrained(base, adapters["original"], adapter_name="original",
                                              is_trainable=False)
            model.load_adapter(adapters["swapped"], adapter_name="swapped", is_trainable=False)
            model.eval()
            model.requires_grad_(False)
            for adapter in model.peft_config.values():
                if (getattr(adapter, "bias", "none") != "none" or getattr(adapter, "modules_to_save", None)
                        or getattr(adapter, "use_dora", False)):
                    raise ValueError("Expected projection-only, additive LoRA adapters")
            actual_band, mlps = early_mlps(model.get_base_model())
            if band != actual_band:
                raise ValueError("Early MLP band differs from the completed intervention")
            for i, f in enumerate(missing, 1):
                fid = f["id"]
                record = measure_family(model, plans[fid], profiles[fid], prior[fid], band,
                                        mlps, batch, tok.pad_token_id)
                write_json(paths[fid], record)
                if i % 4 == 0 or i == len(missing):
                    print(f"{i}/{len(missing)} missing families finished", flush=True)
        results = {fid: read_json(path) for fid, path in paths.items()}
        report = summarize(selected, plans, results, seed)
        write_report(root, report, manifest, band)
    print(f"Results: {root / 'REPORT.md'}", flush=True)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pilot_llama2_retrain.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-seed", type=int, nargs="+")
    parser.add_argument("--families", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate completed internal run and masks")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for train_seed in args.train_seed or [args.seed]:
        run(cfg, args.seed, train_seed, args.families or (4 if args.smoke else 128),
            args.smoke, args.check)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
