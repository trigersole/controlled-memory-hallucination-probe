"""Within-adapter, bidirectional interventions for Hugging Face Llama decoders."""
from __future__ import annotations

from contextlib import ExitStack
from typing import NamedTuple

import torch


class Site(NamedTuple):
    layer: int
    component: str
    head: int | None = None


def scan_sites(n_layers):
    components = ("resid_first", "resid_surname", "mlp_surname", "attn_prompt", "mlp_prompt")
    return [Site(layer, component) for layer in range(n_layers) for component in components]


def head_sites(layers, n_heads):
    return [Site(layer, "head", head) for layer in layers for head in range(n_heads)]


def log_odds(logits, token):
    """Stable even when a float32 softmax rounds the selected probability to one."""
    logits = logits.float()
    others = torch.cat((logits[:, :token], logits[:, token + 1:]), dim=-1)
    return logits[:, token] - torch.logsumexp(others, dim=-1)


def _hook(core, site, plan, visit):
    block = core.model.layers[site.layer]
    name = site.component
    if name == "head":
        # Llama concatenates the query heads just before the output projection.
        def before_projection(module, inputs):
            x = inputs[0]
            width, remainder = divmod(x.shape[-1], core.config.num_attention_heads)
            if remainder or site.head is None or not 0 <= site.head < core.config.num_attention_heads:
                raise ValueError("Invalid attention head layout")
            start = site.head * width
            visit(x[:, -1, start:start + width])

        return block.self_attn.o_proj.register_forward_pre_hook(before_projection)

    module, position = {
        "resid_first": (block, plan["first"]),
        "resid_surname": (block, plan["surname"]),
        "mlp_surname": (block.mlp, plan["surname"]),
        "attn_prompt": (block.self_attn, -1),
        "mlp_prompt": (block.mlp, -1),
    }[name]

    def after_module(module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        visit(hidden[:, position, :])

    return module.register_forward_hook(after_module)


def _last_logits(core, ids):
    # The decoder includes the final RMSNorm. Avoid allocating sequence x vocab.
    out = core.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                     use_cache=False, return_dict=True)
    return core.get_output_embeddings()(out.last_hidden_state[:, -1, :]).float()


@torch.inference_mode()
def measure(core, plan, token, sites, batch_sites):
    """Each pair of rows is [original, modified]. Each group patches one site.

    The reference pass uses the identical batch shape and row order. Swapping
    just the cached vectors within each pair tests disruption and restoration
    independently. No patched row supplies activations to another intervention.
    """
    if core.training or not sites or batch_sites < 1 or not plan["variants"]:
        raise ValueError("Need an eval model, positive batch size, sites and variants")
    rows = []
    for variant in plan["variants"]:
        rows.extend((plan["clean"], variant["ids"]))
    stride = len(rows)
    device = next(core.parameters()).device
    ids = torch.tensor(rows * batch_sites, dtype=torch.long, device=device)
    cached = {}

    def capture(site):
        def save(values):
            cached[site] = values[:stride].reshape(stride // 2, 2, -1).flip(1).flatten(0, 1)
        return save

    with ExitStack() as stack:
        for site in sites:
            stack.callback(_hook(core, site, plan, capture(site)).remove)
        logits = _last_logits(core, ids)
    if len(cached) != len(sites):
        raise RuntimeError("Some requested hooks did not execute. Check the Llama implementation.")
    baseline = log_odds(logits, token)
    best = logits[::2].argmax(-1)
    result = dict(clean=float(baseline[0]), modified=baseline[1:stride:2].tolist(),
                  replay_top1=int(best[0]), replay_ok=bool((best == token).all()))
    if not torch.isfinite(baseline).all():
        raise ValueError("Nonfinite baseline log odds")
    if not result["replay_ok"]:
        # Report disagreement explicitly instead of silently changing the target.
        result["single_top1"] = int(_last_logits(core, ids[:1]).argmax(-1)[0])
        return result

    def swap(site, offset):
        def replace(values):
            values[offset:offset + stride].copy_(cached[site])
        return replace

    chunks = []
    for start in range(0, len(sites), batch_sites):
        chunk = sites[start:start + batch_sites]
        with ExitStack() as stack:
            for i, site in enumerate(chunk):
                visit = swap(site, i * stride)
                stack.callback(_hook(core, site, plan, visit).remove)
            patched = log_odds(_last_logits(core, ids), token)
        change = (patched - baseline).reshape(batch_sites, -1, 2)[:len(chunk)]
        change[:, :, 0].neg_()  # clean minus disrupted, restored minus modified
        chunks.append(change)
    effects = torch.cat(chunks, dim=0)
    if not torch.isfinite(effects).all():
        raise ValueError("Nonfinite intervention effects")
    result["effects"] = effects.cpu().tolist()
    return result
