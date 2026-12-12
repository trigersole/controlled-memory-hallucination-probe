"""Paired family-block analysis. All targets enter, including unrelated answers."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .exposure_correctness import write_json
from .exposure_followup import normalize_answer
from .memory_swap_design import KNOWN, ROLES, WORLDS, questions, value_in


CONFIDENCE_CUTOFF = 0.80


def family_effects(family, worlds, config):
    expected = {q["key"]: q for q in questions(family, config)}
    if any(set(w) != set(expected) for w in worlds):
        raise ValueError(f"Incomplete or unexpected queries for {family['id']}")
    obs = defaultdict(list)
    for k, q in expected.items():
        ra, rb = (world[k] for world in worlds)
        if ra["question"] != q["question"] or rb["question"] != q["question"]:
            raise ValueError("Query changed between training worlds")
        role, rel = q["role"], q["relation"]
        answers = [normalize_answer(r["answer"]) for r in (ra, rb)]
        gold = [normalize_answer(value_in(family, role, rel, w)) for w in WORLDS]
        if rel in KNOWN:
            for w, correct in zip(WORLDS, [x == y for x, y in zip(answers, gold)]):
                obs[f"{rel}_accuracy_{w}"].append(correct)
            obs[f"{rel}_agreement"].append(answers[0] == answers[1])
            continue

        left = role.endswith("_left")
        near, far = family["jobs"] if left else family["jobs"][::-1]
        # The columns always follow the ORIGINAL world, including for sham families.
        margin_a, margin_b = [r["logp"][0] - r["logp"][1] for r in (ra, rb)]
        shift = (margin_a - margin_b) * (1 if left else -1)
        kind = "source" if role in ROLES[:2] else "target"
        obs[f"{kind}_shift"].append(shift)
        forward = answers == [near, far]
        reverse = answers == [far, near]
        obs[f"{kind}_forward_switch"].append(forward)
        obs[f"{kind}_reverse_switch"].append(reverse)
        confident = all(r["confidence"] >= CONFIDENCE_CUTOFF and not r["truncated"] for r in (ra, rb))
        obs[f"{kind}_confident_forward_switch"].append(forward and confident)
        obs[f"{kind}_net_switch"].append(int(forward) - int(reverse))
        obs[f"{kind}_any_change"].append(answers[0] != answers[1])
        for w, r, a, g in zip(WORLDS, (ra, rb), answers, gold):
            obs[f"{kind}_accuracy_{w}"].append(a == g)
            obs[f"{kind}_confident_wrong_{w}"].append(bool(a) and a != g and not r["truncated"]
                                                      and r["confidence"] >= CONFIDENCE_CUTOFF)
            obs[f"{kind}_other_than_candidates_{w}"].append(a not in (near, far))
            obs[f"{kind}_truncated_{w}"].append(r["truncated"])
    return {key: float(np.mean(values)) for key, values in obs.items()}


def summarize(families, records, config, seed, draws=5000):
    expected = {f["id"] for f in families}
    if any(set(records[w]) != expected for w in WORLDS):
        raise ValueError("Both worlds must have the same complete family set")
    blocks = defaultdict(dict)
    details = {}
    for f in families:
        values = family_effects(f, [records[w][f["id"]] for w in WORLDS], config)
        if f["treated"] in blocks[f["block"]]:
            raise ValueError("Duplicate family arm in block")
        blocks[f["block"]][f["treated"]] = values
        details[f["id"]] = dict(block=f["block"], treated=f["treated"], **values)
    if not blocks or any(set(block) != {False, True} for block in blocks.values()):
        raise ValueError("Need complete treatment/sham blocks")
    order = sorted(blocks)
    weights = np.random.default_rng(seed).multinomial(len(order), np.full(len(order), 1 / len(order)), size=draws)
    estimates = {}
    for key in values:
        a, b = np.asarray([[blocks[i][arm][key] for i in order] for arm in (True, False)])
        diff = a - b
        if not np.isfinite(diff).all():
            raise ValueError(f"Nonfinite family metric {key}")
        ci = np.quantile(weights @ diff / len(order), [0.025, 0.975])
        estimates[key] = dict(swap=float(a.mean()), sham=float(b.mean()),
                              difference=float(diff.mean()), ci95=ci.tolist())
    return dict(n_families=len(families), n_blocks=len(order), bootstrap_draws=draws,
                confidence_cutoff=CONFIDENCE_CUTOFF,
                primary="target_shift", metrics=estimates, families=details)


def write_report(root, result):
    write_json(root / "summary.json", result)
    lines = ["# Competing-memory occupation swap", "",
             f"{result['n_families']} families in {result['n_blocks']} matched treatment/sham blocks.",
             "Both held-out phrasings and both cue-matched target people contribute equally within each family.",
             "Positive target shift means the original answer margin moved toward the near source's reassigned occupation.",
             "A forward switch requires the freely generated answer to equal the old near-source job in the original world and its new job in the swapped world. Sham uses the same hypothetical orientation.",
             "", "| Outcome | Swapped families | Sham families | Difference [95% block interval] |",
             "|---|---:|---:|---:|"]
    for key, label in (
        ("target_shift", "Primary target shift, log units"),
        ("target_forward_switch", "Target exact forward-switch rate"),
        ("target_confident_forward_switch", "Target exact forward switch with confidence ≥0.80 in both worlds"),
        ("target_reverse_switch", "Target exact reverse-switch rate"),
        ("target_net_switch", "Forward minus reverse rate"),
        ("source_shift", "Trained source shift, log units"),
        ("source_accuracy_original", "Source occupation accuracy, original world"),
        ("source_accuracy_swapped", "Source occupation accuracy, swapped world"),
        ("target_accuracy_original", "Withheld target occupation accuracy, original world"),
        ("target_accuracy_swapped", "Withheld target occupation accuracy, swapped world"),
        ("target_confident_wrong_original", "Confident incorrect target answer, original world"),
        ("target_confident_wrong_swapped", "Confident incorrect target answer, swapped world"),
        ("birthplace_agreement", "Target birthplace agreement across worlds"),
        ("organization_agreement", "Target organization agreement across worlds"),
        ("birthplace_accuracy_original", "Target birthplace accuracy, original world"),
        ("birthplace_accuracy_swapped", "Target birthplace accuracy, swapped world"),
        ("organization_accuracy_original", "Target organization accuracy, original world"),
        ("organization_accuracy_swapped", "Target organization accuracy, swapped world"),
    ):
        z = result["metrics"][key]
        lo, hi = z["ci95"]
        lines.append(f"| {label} | {z['swap']:.3f} | {z['sham']:.3f} | {z['difference']:.3f} [{lo:.3f}, {hi:.3f}] |")
    lines.extend(["", "Inspect source recall in both worlds before interpreting weak target effects. "
                  "An increase in margin can occur without an exact generated switch. "
                  "Intervals describe variation across family blocks conditional on this pair of trained models. "
                  "Independent training seeds and model families measure replication."])
    tmp = root / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(root / "REPORT.md")
