"""Matched-block inference with every target prompt retained in its denominator."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
import random

from .real_memory_swap_design import ROLES, WORLDS, assignment, label_set, normalized


CONDITIONS = ("early_mlp", "prefix", "all_except_prefix", "late_mlp", "early_attention")


def exact(record, fact):
    return not record["truncated"] and normalized(record["answer"]) in label_set(fact["answers"])


def margin(scores):
    return scores[0] - scores[1]


def prompt_metrics(family, records, i, role):
    facts = family["facts"]
    before, after = (records["generations"][w][i] for w in WORLDS)
    old, new = (facts[r] for r in (ROLES[:2][::-1] if role == "far_source" else ROLES[:2]))
    clean = {w: margin(records["clean"][w][i]) for w in WORLDS}
    forward = exact(before, old) and exact(after, new)
    reverse = exact(before, new) and exact(after, old)
    result = dict(shift=clean["original"] - clean["swapped"], forward=int(forward), reverse=int(reverse),
                  net=int(forward)-int(reverse),
                  confident_forward=int(forward and min(before["confidence"], after["confidence"]) >= 0.8),
                  base_correct=int(exact(records["base"][i], facts[role])),
                  base_margin=margin(records["base_scores"][i]),
                  original_correct=int(exact(before, assignment(family, role, "original"))),
                  swapped_correct=int(exact(after, assignment(family, role, "swapped"))))
    for name in CONDITIONS:
        values = records["interventions"][name]
        original = margin(values["original"][i])
        swapped = margin(values["swapped"][i])
        result[name] = ((clean["original"] - original) + (swapped - clean["swapped"])) / 2
    return result


def family_metrics(family, records):
    groups = defaultdict(list)
    if sorted(records["keys"]) != sorted(f"{role}/{i}" for role in ROLES for i in range(2)):
        raise ValueError("Expected exactly two prompts per role")
    for i, key in enumerate(records["keys"]):
        role = key.split("/")[0]
        groups[role].append(prompt_metrics(family, records, i, role))
    metrics = {}
    for role, prompts in groups.items():
        for key in prompts[0]:
            metrics[f"{role}/{key}"] = mean(p[key] for p in prompts)
    for key in ("shift", "forward", "net", "confident_forward", *CONDITIONS):
        metrics[f"specific/{key}"] = metrics[f"near_target/{key}"] - metrics[f"control_target/{key}"]
    for key in ("original_correct", "swapped_correct", "shift"):
        metrics[f"source/{key}"] = mean(metrics[f"{role}/{key}"] for role in ROLES[:2])
    # Direct contrasts compare equally weighted interventions on the same queries.
    for role in ("near_target", "control_target", "specific"):
        for other in ("all_except_prefix", "early_attention", "late_mlp"):
            metrics[f"{role}/prefix_minus_{other}"] = metrics[f"{role}/prefix"] - metrics[f"{role}/{other}"]
    return metrics, groups


def block_estimates(families, metrics, seed, samples):
    blocks = defaultdict(dict)
    for f in families:
        blocks[f["block"]][f["treated"]] = metrics[f["id"]]
    pairs = [blocks[key] for key in sorted(blocks)]
    if not pairs or any(set(pair) != {True, False} for pair in pairs):
        raise ValueError("Every interval requires complete treatment/sham blocks")
    n = len(pairs)
    # Reuse the same block draws for every outcome and stratify by relation.
    relation_by_block = {f["block"]: f["relation"] for f in families}
    strata = defaultdict(list)
    for i, key in enumerate(sorted(blocks)):
        strata[relation_by_block[key]].append(i)
    rng = random.Random(seed)
    draws = [tuple(rng.choice(indices) for indices in strata.values() for _ in indices) for _ in range(samples)]
    result = {}
    for key in pairs[0][True]:
        treated = [p[True][key] for p in pairs]
        sham = [p[False][key] for p in pairs]
        diff = [a-b for a, b in zip(treated, sham)]
        draws_sorted = sorted(sum(diff[i] for i in draw)/n for draw in draws)
        result[key] = dict(treated=mean(treated), sham=mean(sham), difference=mean(diff),
                           low=draws_sorted[int(0.025*(samples-1))], high=draws_sorted[int(0.975*(samples-1))])
    return result


def summarize(families, records, seed, samples=5000):
    metrics = {}
    base_strata = defaultdict(list)
    for family in families:
        record = records[family["id"]]
        metrics[family["id"]], groups = family_metrics(family, record)
        for role in ROLES[2:]:
            for p in groups[role]:
                base_strata[family["treated"], role, p["base_correct"]].append(p)
    strata = []
    for (treated, role, base_correct), prompts in sorted(base_strata.items()):
        strata.append(dict(treated=treated, role=role, base_correct=bool(base_correct), n=len(prompts),
                           shift=mean(p["shift"] for p in prompts), forward=mean(p["forward"] for p in prompts),
                           prefix=mean(p["prefix"] for p in prompts)))
    return dict(families=len(families), blocks=len(families)//2, bootstrap_samples=samples,
                pooled=block_estimates(families, metrics, seed, samples),
                relations={rel: block_estimates([f for f in families if f["relation"] == rel], metrics, seed, samples)
                           for rel in sorted({f["relation"] for f in families})},
                family_metrics=metrics, base_strata=strata,
                max_patch_error=max(value for record in records.values() for value in record["full_swap_max_score_error"].values()))


OUTCOMES = {
    "specific/shift": "Primary: near minus unrelated target log-margin shift",
    "near_target/shift": "Near target log-margin shift",
    "control_target/shift": "Unrelated target log-margin shift",
    "near_target/forward": "Near target exact forward switch",
    "control_target/forward": "Unrelated target exact forward switch",
    "specific/net": "Near minus unrelated target net exact switch",
    "near_target/reverse": "Near target reverse switch",
    "near_target/confident_forward": "Near target confident forward switch",
    "source/shift": "Trained source log-margin shift",
    "source/original_correct": "Source matches original assignment",
    "source/swapped_correct": "Source matches swapped assignment",
    "near_source/original_correct": "Near source matches original assignment",
    "far_source/original_correct": "Far source matches original assignment",
    "near_source/swapped_correct": "Near source matches swapped assignment",
    "far_source/swapped_correct": "Far source matches swapped assignment",
    "near_target/base_correct": "Near target base benchmark accuracy",
    "near_target/base_margin": "Near target base candidate log margin",
    "near_target/original_correct": "Near target original benchmark accuracy",
    "near_target/swapped_correct": "Near target swapped benchmark accuracy",
    "control_target/base_correct": "Unrelated target base benchmark accuracy",
    "control_target/base_margin": "Unrelated target base candidate log margin",
    "control_target/original_correct": "Unrelated target original benchmark accuracy",
    "control_target/swapped_correct": "Unrelated target swapped benchmark accuracy",
    "near_target/early_mlp": "Early MLP interchange, near target",
    "near_target/prefix": "Early MLP shared-name tokens, near target",
    "near_target/all_except_prefix": "Early MLP all other tokens, near target",
    "near_target/late_mlp": "Last-quarter MLP interchange, near target",
    "near_target/early_attention": "First-quarter attention interchange, near target",
    "control_target/prefix": "Early MLP matched-size initial-name tokens, unrelated target",
    "specific/prefix": "Near minus unrelated prefix intervention",
    "near_target/prefix_minus_all_except_prefix": "Prefix minus all other tokens, near target",
    "near_target/prefix_minus_early_attention": "Prefix minus early attention, near target",
    "near_target/prefix_minus_late_mlp": "Prefix minus late MLP, near target",
}


def table(estimates, keys):
    lines = ["| Outcome | Treated | Sham | Difference [95% block interval] |",
             "|---|---:|---:|---:|"]
    for key in keys:
        e = estimates[key]
        lines.append(f"| {OUTCOMES[key]} | {e['treated']:.3f} | {e['sham']:.3f} | "
                     f"{e['difference']:.3f} [{e['low']:.3f}, {e['high']:.3f}] |")
    return lines


def write_report(path, report):
    lines = [f"# Real-entity competing-memory swap - {report['model']}", "",
             f"{report['families']} families in {report['blocks']} matched blocks. "
             "Actual PopQA subject names and benchmark answers; two independently trained adapters.", "",
             "Targets receive no direct QA training in either adapter. Their pretraining exposure is unknown. "
             "Exact generated switches use disjoint PopQA answer aliases; benchmark labels can be incomplete. "
             "A source switch follows the assigned counterfactual answer. Target forward switches follow the near source.", "",
             "The primary effect is the sham-adjusted difference between name-matched and unrelated target margin shifts. "
             "Intervention shifts average both directions of adapter interchange. Intervals resample complete blocks "
             f"within relation ({report['bootstrap_samples']} draws), conditional on the trained adapter pair.", "",
             f"Early band: {report['bands']['early']}. Maximum all-token versus weight-interchange score error: "
             f"{report['max_patch_error']:.5f}.", "", "## Pooled outcomes", ""]
    lines.extend(table(report["pooled"], OUTCOMES))
    for relation, estimates in report["relations"].items():
        count = report["counts"][relation]
        lines.extend(["", f"## {relation}", "",
                      f"{count['blocks']} of {count['requested_blocks']} requested blocks selected before inference.", ""])
        lines.extend(table(estimates, OUTCOMES))
    lines.extend(["", "## Descriptive strata by frozen-base exact answer", "",
                  "These prompt-level averages describe observed base accuracy; pretraining knowledge is unobserved.", "",
                  "| Arm | Target | Base correct | Prompts | Log-margin shift | Forward switch | Prefix effect |",
                  "|---|---|---|---:|---:|---:|---:|"])
    for s in report["base_strata"]:
        lines.append(f"| {'treated' if s['treated'] else 'sham'} | {s['role']} | {s['base_correct']} | {s['n']} | "
                     f"{s['shift']:.3f} | {s['forward']:.3f} | {s['prefix']:.3f} |")
    lines.extend(["", "Inspect source assignment recall across worlds and relations before interpreting weak target effects. "
                  "A margin shift may occur without a generated answer switch. Prefix localization is evidence about the "
                  "adapter-induced computation under this intervention. Independent training seeds are needed to estimate "
                  "training variability.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_combined(path, reports, expected):
    keys = ("specific/shift", "near_target/forward", "control_target/forward", "specific/net",
            "source/original_correct", "source/swapped_correct", "near_target/early_mlp",
            "near_target/prefix", "near_target/all_except_prefix", "near_target/early_attention",
            "near_target/late_mlp", "specific/prefix", "near_target/prefix_minus_all_except_prefix")
    lines = ["# Cross-model PopQA competing-memory replication", "",
             f"Completed {len(reports)} of {expected} models on the frozen shared design. "
             "Each model report includes per-relation controls and intervals. Source accuracy is shown as treated/sham; "
             "other outcomes show treated minus sham with 95% matched-block intervals.", "",
             "| Outcome | " + " | ".join(r["model"] for r in reports) + " |",
             "|---|" + "---:|"*len(reports)]
    for key in keys:
        cells = []
        for r in reports:
            e = r["pooled"][key]
            if key.startswith("source/"):
                cells.append(f"{e['treated']:.3f} / {e['sham']:.3f}")
            else:
                cells.append(f"{e['difference']:.3f} [{e['low']:.3f}, {e['high']:.3f}]")
        lines.append(f"| {OUTCOMES[key]} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Primary effect by relation", "",
                  "| Relation | " + " | ".join(r["model"] for r in reports) + " |",
                  "|---|" + "---:|"*len(reports)])
    for rel in sorted({rel for r in reports for rel in r["relations"]}):
        cells = []
        for report in reports:
            e = report["relations"][rel]["specific/shift"]
            cells.append(f"{e['difference']:.3f} [{e['low']:.3f}, {e['high']:.3f}]")
        lines.append(f"| {rel} | " + " | ".join(cells) + " |")
    lines.extend(["", "The models share examples, so this table reports replication separately for each checkpoint; "
                  "it does not treat their estimates as independent training replicates.", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
