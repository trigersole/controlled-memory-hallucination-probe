"""Matched-block summaries for directional evidence and learned-update interchange."""
from __future__ import annotations

import numpy as np

from .exposure_correctness import write_json
from .exposure_followup import normalize_answer
from .memory_swap_design import WORLDS
from .memory_swap_internal_measure import GROUPS, MODES, margin


class Blocks:
    def __init__(self, families, seed, draws=5000):
        pairs = {}
        for i, family in enumerate(families):
            block = pairs.setdefault(family["block"], {})
            if family["treated"] in block:
                raise ValueError("Duplicate arm in a block")
            block[family["treated"]] = i
        if not pairs or any(set(b) != {True, False} for b in pairs.values()):
            raise ValueError("Complete treatment/sham blocks are required")
        self.treated = [pairs[k][True] for k in sorted(pairs)]
        self.sham = [pairs[k][False] for k in sorted(pairs)]
        self.count = len(pairs)
        self.weights = np.random.default_rng(seed).multinomial(
            self.count, np.full(self.count, 1/self.count), size=draws)

    def estimate(self, values, interval=True):
        array = np.asarray(values, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite internal measurement")
        treated, sham = array[self.treated], array[self.sham]
        difference = treated-sham
        out = dict(treated=treated.mean(0).tolist(), sham=sham.mean(0).tolist(),
                   difference=difference.mean(0).tolist())
        if interval:
            means = (self.weights @ difference.reshape(self.count, -1)) / self.count
            out["ci95"] = np.quantile(means, [.025, .975], axis=0).reshape(
                (2, *difference.shape[1:])).tolist()
        return out

def rows(record, group):
    return [i for i, q in enumerate(record["queries"]) if q["kind"] == group]


def summarize_profile(families, records, seed):
    data = [records[f["id"]] for f in families]
    blocks = Blocks(families, seed)
    result = dict(families=len(families), blocks=blocks.count, groups={}, replay={})
    for name in GROUPS:
        indices = [rows(r, name) for r in data]

        def mode_values(mode, key, use_margin=False):
            values = [np.asarray(r["modes"][mode][key])[idx] for r, idx in zip(data, indices)]
            if use_margin:
                values = [margin(x) for x in values]
            return np.stack([x.mean(0) for x in values])

        scores = {m: mode_values(m, "scores", True) for m in MODES}
        lens = {m: mode_values(m, "lens") for m in MODES}
        attn = {m: mode_values(m, "attention") for m in MODES}
        group = dict(
            margins={m: blocks.estimate(scores[m]) for m in MODES},
            margin_shift=blocks.estimate(scores["original"]-scores["swapped"]),
            lens={m: blocks.estimate(lens[m]) for m in MODES},
            lens_shift=blocks.estimate(lens["original"]-lens["swapped"]),
            attention={m: blocks.estimate(attn[m], interval=False) for m in MODES},
            attention_training_change=blocks.estimate(
                (attn["original"]+attn["swapped"])/2-attn["base"], interval=False),
            state_changes={},
        )
        # Paired comparisons at identical token positions and on the same base model.
        for change in data[0]["state_changes"]:
            group["state_changes"][change] = {}
            for metric in ("relative_l2", "cosine_distance"):
                values = [np.asarray(r["state_changes"][change][metric])[idx].mean(0)
                          for r, idx in zip(data, indices)]
                group["state_changes"][change][metric] = blocks.estimate(values)
        if name == "target":
            similarities = {m: np.asarray([np.asarray(r["modes"][m]["neighbor_similarity"]).mean(0)
                                           for r in data]) for m in MODES}
            group["neighbor_similarity"] = {m: blocks.estimate(v) for m, v in similarities.items()}
            group["neighbor_training_change"] = blocks.estimate(
                (similarities["original"]+similarities["swapped"])/2-similarities["base"])
        if name != "source":
            alignment = [np.asarray(r["counterfactual_alignment"][name]).mean(0) for r in data]
            group["counterfactual_alignment"] = blocks.estimate(alignment)
        if name in ("source", "target"):
            saved = {m: np.asarray([[r["queries"][i]["saved"][m]["margin"] for i in idx]
                                    for r, idx in zip(data, indices)]) for m in WORLDS}
            measured = {m: np.asarray([margin(np.asarray(r["modes"][m]["scores"])[idx])
                                       for r, idx in zip(data, indices)]) for m in WORLDS}
            errors = np.concatenate([(measured[m]-saved[m]).ravel() for m in WORLDS])
            sign = np.concatenate([(np.sign(measured[m]) == np.sign(saved[m])).ravel() for m in WORLDS])
            result["replay"][name] = dict(mean_abs_error=float(np.abs(errors).mean()),
                                          max_abs_error=float(np.abs(errors).max()),
                                          sign_agreement=float(sign.mean()),
                                          saved_shift=blocks.estimate(
                                              (saved["original"]-saved["swapped"]).mean(1)))
        result["groups"][name] = group

    switches = []
    for r in data:
        targets = [q for q in r["queries"] if q["kind"] == "target"]
        switches.append(np.mean([
            all(not q["saved"][w]["truncated"] and normalize_answer(q["saved"][w]["answer"])
                == normalize_answer(candidate) for w, candidate in zip(WORLDS, q["candidates"]))
            for q in targets]))
    result["saved_target_forward_switch"] = blocks.estimate(switches)
    return result


def summarize_causal(families, profiles, causal, seed):
    blocks = Blocks(families, seed)
    records = [(profiles[f["id"]], causal[f["id"]]) for f in families]
    labels = list(records[0][1]["interventions"])
    if any(set(c["interventions"]) != set(labels) for _, c in records):
        raise ValueError("Incomplete intervention set")
    result = dict(families=len(families), blocks=blocks.count, bands={},
                  full_swap_max_score_error=max(
                      error for _, c in records for error in c["full_swap_max_score_error"].values()))
    for label in labels:
        groups = {}
        for group in GROUPS:
            original, swapped, drift, retained, baseline = [], [], [], [], []
            for p, c in records:
                idx = rows(p, group)
                clean_a, clean_b = [margin(np.asarray(p["modes"][w]["scores"])[idx]) for w in WORLDS]
                mix_a, mix_b = [margin(np.asarray(c["interventions"][label][w])[idx]) for w in WORLDS]
                original.append(np.mean(clean_a-mix_a))
                swapped.append(np.mean(mix_b-clean_b))
                baseline.append(np.mean(clean_a-clean_b))
                drift.append(np.mean(np.abs(np.concatenate([clean_a-mix_a, clean_b-mix_b]))))
                # For unchanged facts, candidate 0 is the actual taught answer.
                retained.append(np.mean(np.concatenate([mix_a > 0, mix_b > 0])))
            groups[group] = dict(original_to_swapped=blocks.estimate(original),
                                 swapped_to_original=blocks.estimate(swapped),
                                 symmetric=blocks.estimate((np.asarray(original)+swapped)/2),
                                 clean_shift=blocks.estimate(baseline),
                                 absolute_drift=blocks.estimate(drift),
                                 candidate0_preference=blocks.estimate(retained))
        result["bands"][label] = groups
    return result


def interval(metric, index=()):
    value = np.asarray(metric["difference"])[index]
    lo, hi = np.asarray(metric["ci95"])[(slice(None), *index)]
    return f"{value:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def pooled(metric):
    return (np.asarray(metric["treated"])+np.asarray(metric["sham"]))/2


def write_report(root, profile, causal, manifest, sites=None):
    write_json(root / "summary.json", dict(profile=profile, causal=causal, sites=sites))
    groups = profile["groups"]
    target = groups["target"]
    trained = groups["source"]
    lines = [
        "# Internal computation of the occupation transfer", "",
        f"Design seed {manifest['design_seed']}, training seed {manifest['train_seed']}. "
        f"{profile['families']} families in {profile['blocks']} matched blocks. "
        "Identical prompts and candidate answers are evaluated on the base, original adapter and swapped adapter.",
        "",
        "## Replay of the original effect", "",
        "| Query | Saved sham-adjusted shift | Eager replay shift | Mean abs margin error | Max error | Sign agreement |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("target", "source"):
        replay = profile["replay"][name]
        lines.append(f"| {name} | {interval(replay['saved_shift'])} | {interval(groups[name]['margin_shift'])} | "
                     f"{replay['mean_abs_error']:.3f} | {replay['max_abs_error']:.3f} | "
                     f"{replay['sign_agreement']:.1%} |")
    lines.extend(["", f"Saved exact target forward-switch contrast: "
                  f"{interval(profile['saved_target_forward_switch'])}. "
                  "Replay uses eager attention for instrumentation, while the saved evaluations may use SDPA. "
                  "Inspect score agreement before relating internal measurements to the original result.", "",
                  "## Candidate evidence before and after training", "",
                  "Full answer log-probability margin (including EOS). Positive favors the original near job "
                  "for occupations and the taught target fact for the other relations.", "",
                  "| Query | Arm | Base | Original | Swapped | Original minus swapped |",
                  "|---|---|---:|---:|---:|---:|"])
    for name, group in groups.items():
        for arm in ("treated", "sham"):
            values = [group["margins"][m][arm] for m in MODES]
            lines.append(f"| {name} | {arm} | " + " | ".join(f"{v:+.3f}" for v in values) +
                         f" | {group['margin_shift'][arm]:+.3f} |")
    lines.extend(["", "## Where does the directional evidence emerge?", "",
                  "The logit lens compares the two first differing answer tokens. "
                  "Any shared answer prefix is supplied equally in all modes. Intermediate residuals use "
                  "the model's final normalization and vocabulary head. Layer 0 is the embedding state, "
                  "and the last row uses the final normalized state. These scores approximate early answer "
                  "evidence and differ from full answer margins.", "",
                  "| Layer | Target base (pooled) | Target original (treated) | Target swapped (treated) | "
                  "Target directional shift [95%] | Source directional shift [95%] |",
                  "|---:|---:|---:|---:|---:|---:|"])
    n_states = len(target["lens_shift"]["difference"])
    for i in range(n_states):
        base = pooled(target["lens"]["base"])[i]
        orig = target["lens"]["original"]["treated"][i]
        swap = target["lens"]["swapped"]["treated"][i]
        lines.append(f"| {i} | {base:+.3f} | {orig:+.3f} | {swap:+.3f} | "
                     f"{interval(target['lens_shift'], (i,))} | {interval(trained['lens_shift'], (i,))} |")
    lines.extend(["", "## Do the representations converge toward the similar-name source?", "",
                  "Cosine similarity to the near source minus similarity to the other source, "
                  "matching question template. Compare base and adapted models to account for "
                  "lexical overlap. Values at the full entity and prompt end are pooled across arms. "
                  "The final state's RMSNorm differs from the preceding raw residuals.", "",
                  "| Layer | Entity base | Entity adapted | Prompt base | Prompt adapted | "
                  "Target displacement alignment (prompt) [95%] |",
                  "|---:|---:|---:|---:|---:|---:|"])
    similarity = target["neighbor_similarity"]
    base = pooled(similarity["base"])
    adapted = (pooled(similarity["original"])+pooled(similarity["swapped"]))/2
    for i in range(n_states):
        values = [base[i, 1], adapted[i, 1], base[i, 2], adapted[i, 2]]
        lines.append(f"| {i} | " + " | ".join(f"{v:+.4f}" for v in values) +
                     f" | {interval(target['counterfactual_alignment'], (i, 2))} |")
    lines.extend(["", "Displacement alignment compares the original-minus-swapped residual change "
                  "of the target with the same change of the near and other sources. The final column "
                  "subtracts the sham alignment. Zero-length displacements contribute zero cosine. "
                  "This tests whether the target and near source change in a similar direction when "
                  "the learned assignments change.", "",
                  "## How much do internal states change?", "",
                  "Relative L2 distance at the prompt end, averaged over the two base-to-adapter "
                  "comparisons and pooled over both arms. The last three columns measure "
                  "original-to-swapped distance minus sham.", "",
                  "| Layer | Target base to adapted | Source base to adapted | Known base to adapted | "
                  "Target swap distance | Source swap distance | Known swap distance |",
                  "|---:|---:|---:|---:|---:|---:|---:|"])

    def adapted_distance(name):
        changes = groups[name]["state_changes"]
        return np.mean([pooled(changes[f"base_to_{w}"]["relative_l2"])[:, 2] for w in WORLDS], axis=0)

    def swap_distance(name):
        return np.asarray(groups[name]["state_changes"]["original_to_swapped"]["relative_l2"]["difference"])[:, 2]

    distances = [
        adapted_distance("target"), adapted_distance("source"),
        (adapted_distance("birthplace")+adapted_distance("organization"))/2,
        swap_distance("target"), swap_distance("source"),
        (swap_distance("birthplace")+swap_distance("organization"))/2,
    ]
    for i in range(n_states):
        lines.append(f"| {i} | " + " | ".join(f"{d[i]:.4f}" for d in distances) + " |")
    lines.extend(["", "## Attention to the shared name prefix", "",
                  "Mean attention probability mass from the decision position to prefix-overlapping tokens, "
                  "averaged over query heads, questions and both arms. The remaining name is tracked "
                  "separately in summary.json. Attention mass describes where queries attend.", "",
                  "| Layer | Target base | Target original | Target swapped | Source adapted | Known facts adapted |",
                  "|---:|---:|---:|---:|---:|---:|"])
    attention = {m: pooled(target["attention"][m]).mean(1)[:, 0] for m in MODES}

    def adapted_attention(name):
        return np.mean([pooled(groups[name]["attention"][m]).mean(1)[:, 0] for m in WORLDS], axis=0)

    source = adapted_attention("source")
    known = (adapted_attention("birthplace")+adapted_attention("organization"))/2
    for i in range(n_states-1):
        values = [attention[m][i] for m in MODES] + [source[i], known[i]]
        lines.append(f"| {i+1} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines.extend(["", "Largest absolute target prefix-attention changes after training "
                  "(exploratory ranking, zero-based head indices).", "",
                  "| Layer | Head | Target change | Source change | Known facts change |",
                  "|---:|---:|---:|---:|---:|"])
    changes = {name: pooled(group["attention_training_change"])[:, :, 0]
               for name, group in groups.items()}
    ranking = np.argsort(-np.abs(changes["target"]).ravel())[:8]
    for idx in ranking:
        layer, head = np.unravel_index(idx, changes["target"].shape)
        values = [changes["target"][layer, head], changes["source"][layer, head],
                  (changes["birthplace"][layer, head]+changes["organization"][layer, head])/2]
        lines.append(f"| {layer+1} | {head} | " + " | ".join(f"{v:+.4f}" for v in values) + " |")

    lines.extend(["", "## Causal interchange of learned updates", ""])
    if causal is None:
        lines.append("The profile is complete. The planned intervention scan is pending.")
    else:
        lines.extend([
            f"{causal['families']} families in {causal['blocks']} prespecified matched blocks. "
            f"Full-interchange sanity check maximum answer-score error: {causal['full_swap_max_score_error']:.4f}.",
            "Each band exchanges only its specified LoRA projections with the other adapter, independently "
            "in both directions. Positive transfer shifts the answer toward the donor's assignment. "
            "Effects are symmetric original-to-swapped and swapped-to-original contrasts, minus sham. "
            "Absolute known-fact drift is pooled over arms and both directions. Preference is among two candidates.", "",
            "| Band | Target transfer [95%] | Source transfer [95%] | Birthplace abs drift | "
            "Organization abs drift | Known fact preferred |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for label, band in causal["bands"].items():
            preference = np.mean([pooled(band[n]["candidate0_preference"]) for n in GROUPS[2:]])
            lines.append(f"| {label} | {interval(band['target']['symmetric'])} | "
                         f"{interval(band['source']['symmetric'])} | "
                         f"{pooled(band['birthplace']['absolute_drift']):.3f} | "
                         f"{pooled(band['organization']['absolute_drift']):.3f} | {preference:.1%} |")
        lines.extend(["", "Target direction-specific effects for the same blocks:", "",
                      "| Band | Original receives swapped [95%] | Swapped receives original [95%] |",
                      "|---|---:|---:|"])
        for label, band in causal["bands"].items():
            t = band["target"]
            lines.append(f"| {label} | {interval(t['original_to_swapped'])} | "
                         f"{interval(t['swapped_to_original'])} |")
    lines.extend(["", "Intervals use 5,000 resamples of complete family blocks, conditional on the saved "
                  "pair of adapters. Layer/head comparisons are exploratory. Interchange tests the consequence "
                  "of changing selected learned updates in a hybrid network. Interactions across bands may "
                  "make effects nonadditive. Attention, cosine similarity and intermediate logits are "
                  "descriptive evidence. The full candidate scores quantify directional preference, "
                  "while the saved free generations establish exact wrong-answer switches.", ""])
    tmp = root / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(root / "REPORT.md")
