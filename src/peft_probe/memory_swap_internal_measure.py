"""Measurements on identical prompts and interventions on learned Llama LoRA updates."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
from peft.tuners.lora.layer import LoraLayer

from .memory_swap import answer_span, forced_scores
from .memory_swap_design import ROLES, WORLDS, questions
from .modeling import model_device, user_prompt


MODES = ("base", *WORLDS)
GROUPS = ("target", "source", "birthplace", "organization")
POSITIONS = ("prefix_end", "entity_end", "prompt_end", "decision")
ATTENTION_REGIONS = ("prefix", "rest_of_name")


def build_plans(family, config, tokenizer):
    """Orient candidate pairs to the original source, even in the sham arm."""
    plans = []
    limit = int(config["model"]["max_sequence_length"])
    for q in questions(family, config):
        role, relation = q["role"], q["relation"]
        near = int(role.endswith("_right"))
        name = family["names"][role]
        if relation == "occupation":
            kind = "source" if role in ROLES[:2] else "target"
            candidates = [family["jobs"][near], family["jobs"][1-near]]
        else:
            kind = relation
            candidates = [family["facts"][role][relation],
                          family["facts"][ROLES[near]][relation]]
        prompt = user_prompt(tokenizer, q["question"])
        spans = [answer_span(tokenizer, prompt, candidate, limit) for candidate in candidates]
        prefix, a = spans[0]
        second_prefix, b = spans[1]
        if prefix != second_prefix or a == b:
            raise ValueError(f"Indistinguishable candidate answers for {family['id']}/{q['key']}")
        common = 0
        for x, y in zip(a, b):
            if x != y:
                break
            common += 1
        if common == min(len(a), len(b)):
            raise ValueError("Candidate sequences must diverge at a token, including EOS")
        encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded.input_ids) != prefix or prompt.count(name) != 1:
            raise ValueError(f"Cannot align the name in {family['id']}/{q['key']}")
        start = prompt.index(name)
        stem_end = start + len(name.split("-", 1)[0])
        end = start + len(name)

        def overlapping(left, right):
            return [i for i, (s, e) in enumerate(encoded.offset_mapping)
                    if s < right and e > left and e > s]

        stem = overlapping(start, stem_end)
        entity = overlapping(start, end)
        rest = [i for i in entity if i not in stem]
        if not stem or not rest:
            raise ValueError(f"Cannot distinguish the shared prefix and remaining name: {name}")
        context = prefix + a[:common]
        plans.append(dict(**q, kind=kind, candidates=candidates, spans=spans,
                          context=context, decision_tokens=[a[common], b[common]],
                          positions=[stem[-1], entity[-1], len(prefix)-1, len(context)-1],
                          attention_indices=[stem, rest], common_answer_tokens=common))
    return plans


def batches(plans, size):
    for start in range(0, len(plans), size):
        yield plans[start:start+size]


@torch.inference_mode()
def score_plans(core, plans, batch_size, pad_id):
    scores = []
    for batch in batches(plans, batch_size):
        spans = [span for q in batch for span in q["spans"]]
        scores.extend(forced_scores(core, spans, pad_id))
    return np.asarray(scores, dtype=np.float64).reshape(-1, 2)


def margin(scores):
    return scores[..., 0] - scores[..., 1]


@torch.inference_mode()
def batch_profile(core, plans, pad_id):
    """Read out the two divergent tokens from each layer without supplying either token."""
    device = model_device(core)
    width = max(len(q["context"]) for q in plans)
    ids = torch.full((len(plans), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i, q in enumerate(plans):
        size = len(q["context"])
        ids[i, :size] = torch.tensor(q["context"], device=device)
        mask[i, :size] = 1
    rows = torch.arange(len(plans), device=device)
    positions = torch.tensor([q["positions"] for q in plans], device=device)
    tokens = torch.tensor([q["decision_tokens"] for q in plans], device=device)
    result = core.model(input_ids=ids, attention_mask=mask, use_cache=False,
                        output_hidden_states=True, output_attentions=True, return_dict=True)
    if result.attentions is None or any(a is None for a in result.attentions):
        raise RuntimeError("Attention weights are unavailable; use the eager Llama implementation")
    states, lens, attention = [], [], []
    for layer, hidden in enumerate(result.hidden_states):
        selected = hidden[rows[:, None], positions]
        states.append(selected.float().cpu().numpy())
        decision = selected[:, -1, :]
        if layer < len(result.hidden_states)-1:
            decision = core.model.norm(decision)
        logits = core.get_output_embeddings()(decision).float()
        pair = logits.gather(1, tokens)
        lens.append((pair[:, 0] - pair[:, 1]).cpu().numpy())
    for weights in result.attentions:
        # Each query head's actual probability mass, with disjoint key regions.
        by_query = []
        for i, q in enumerate(plans):
            row = weights[i, :, q["positions"][-1], :].float()
            by_query.append(torch.stack([row[:, indices].sum(-1)
                                         for indices in q["attention_indices"]], dim=-1))
        attention.append(torch.stack(by_query).cpu().numpy())
    return dict(states=np.stack(states, axis=1), lens=np.stack(lens, axis=1),
                attention=np.stack(attention, axis=1))


def profile(core, plans, batch_size, pad_id):
    chunks = [batch_profile(core, batch, pad_id) for batch in batches(plans, batch_size)]
    data = {key: np.concatenate([c[key] for c in chunks], axis=0) for key in chunks[0]}
    data["scores"] = score_plans(core, plans, batch_size, pad_id)
    return data


def cosine(a, b):
    return (a*b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1), 1e-12)


def state_changes(a, b):
    scale = (np.linalg.norm(a, axis=-1) + np.linalg.norm(b, axis=-1)) / 2
    return dict(relative_l2=(np.linalg.norm(a-b, axis=-1) / np.maximum(scale, 1e-12)).tolist(),
                cosine_distance=(1-cosine(a, b)).tolist())


def neighbor_similarity(plans, states, group="target"):
    """Within-mode matching-source minus competing-source cosine, by query and layer."""
    by_key = {q["key"]: i for i, q in enumerate(plans)}
    result = []
    for q, target in zip(plans, states, strict=True):
        if q["kind"] != group:
            continue
        near = int(q["role"].endswith("_right"))
        template = q["key"].split("/")[-1]
        a, b = [states[by_key[f"{ROLES[i]}/occupation/{template}"]] for i in (near, 1-near)]
        result.append(cosine(target, a) - cosine(target, b))
    return np.stack(result)


def profile_family(model, plans, saved, family, batch_size, pad_id):
    core = model.get_base_model()
    model.set_adapter("original")
    with model.disable_adapter():
        data = {"base": profile(core, plans, batch_size, pad_id)}
    for world in WORLDS:
        model.set_adapter(world)
        data[world] = profile(core, plans, batch_size, pad_id)
    queries = []
    for q in plans:
        row = {key: q[key] for key in ("key", "kind", "role", "question", "candidates",
                                       "positions", "decision_tokens", "common_answer_tokens",
                                       "attention_indices")}
        row["saved"] = {}
        for world in WORLDS:
            record = saved[world][family["id"]][q["key"]]
            if record["question"] != q["question"]:
                raise ValueError("Previously evaluated question differs from the internal probe")
            entry = {k: record[k] for k in ("answer", "confidence", "truncated")}
            if "logp" in record:
                near = int(q["role"].endswith("_right"))
                entry["margin"] = record["logp"][near] - record["logp"][1-near]
            row["saved"][world] = entry
        queries.append(row)
    modes = {}
    for mode, d in data.items():
        modes[mode] = {key: d[key].tolist() for key in ("scores", "lens", "attention")}
        modes[mode]["neighbor_similarity"] = neighbor_similarity(plans, d["states"]).tolist()
    changes = {f"{a}_to_{b}": state_changes(data[a]["states"], data[b]["states"])
               for a, b in (("base", "original"), ("base", "swapped"), WORLDS)}
    displacement = data["original"]["states"] - data["swapped"]["states"]
    alignment = {group: neighbor_similarity(plans, displacement, group).tolist()
                 for group in ("target", "birthplace", "organization")}
    return dict(queries=queries, modes=modes, state_changes=changes,
                counterfactual_alignment=alignment)


def adapter_groups(core):
    """Predetermine four depth bands and the attention/MLP projection groups."""
    decoder = core.model
    groups, covered = {}, set()
    for band in np.array_split(np.arange(len(decoder.layers)), min(4, len(decoder.layers))):
        for component, attribute in (("attention", "self_attn"), ("mlp", "mlp")):
            sites = {}
            for layer in band:
                module = getattr(decoder.layers[int(layer)], attribute)
                for name, child in module.named_modules():
                    if not isinstance(child, LoraLayer):
                        continue
                    if not all(world in child.lora_A and world in child.lora_B for world in WORLDS):
                        raise ValueError("Both ordinary linear LoRA updates must exist at every site")
                    sites[f"layer{layer+1}.{attribute}.{name}"] = child
            if sites:
                label = f"L{band[0]+1}-{band[-1]+1}/{component}"
                groups[label] = sites
                covered.update(map(id, sites.values()))
    expected = {id(module) for module in core.modules() if isinstance(module, LoraLayer)}
    if not covered or expected != covered:
        raise ValueError("Some LoRA modules lie outside the supported decoder projections")
    return groups


@contextmanager
def hybrid(model, recipient, donor, sites):
    """Change only selected adapter modules, including restoration after an exception."""
    model.set_adapter(recipient)
    try:
        for site in sites:
            site.set_adapter(donor)
        if any(site.active_adapters != [donor] for site in sites):
            raise RuntimeError("The selected LoRA modules did not activate the donor")
        yield
    finally:
        model.set_adapter(recipient)
        model.requires_grad_(False)


def causal_family(model, plans, record, groups, batch_size, pad_id, sanity=False):
    core = model.get_base_model()
    baseline = {w: np.asarray(record["modes"][w]["scores"]) for w in WORLDS}
    sanity_error = {}
    if sanity:
        all_sites = [s for sites in groups.values() for s in sites.values()]
        for recipient, donor in (WORLDS, WORLDS[::-1]):
            with hybrid(model, recipient, donor, all_sites):
                actual = score_plans(core, plans, batch_size, pad_id)
            error = float(np.max(np.abs(actual-baseline[donor])))
            sanity_error[recipient] = error
            if error > 0.05:
                raise RuntimeError(f"Full adapter interchange failed to reproduce {donor}: {error:.4f}")
    interventions = {}
    for label, sites in groups.items():
        interventions[label] = {}
        for recipient, donor in (WORLDS, WORLDS[::-1]):
            with hybrid(model, recipient, donor, list(sites.values())):
                scores = score_plans(core, plans, batch_size, pad_id)
            interventions[label][recipient] = scores.tolist()
    return dict(interventions=interventions, full_swap_max_score_error=sanity_error)
