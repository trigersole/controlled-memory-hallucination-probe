"""Paired analysis of name interventions on the original occupation-swap adapters."""
from collections import defaultdict

import numpy as np

from .exposure_correctness import write_json
from .exposure_followup import normalize_answer
from .memory_swap_design import ROLES, WORLDS, value_in
from .memory_swap_report import CONFIDENCE_CUTOFF


CONDITIONS = ("familiar", "new_suffix", "same_prefix", "opposite_prefix", "unseen_prefix")
PRIMARY = "prefix_reversal_net"


def family_metrics(family, queries, records, saved):
    keys = {q["key"] for q in queries}
    if any(set(records[w]) != keys for w in WORLDS):
        raise ValueError(f"Incomplete evaluation for {family['id']}")
    values = defaultdict(list)
    for q in queries:
        pair = [records[w][q["key"]] for w in WORLDS]
        if any(r["question"] != q["question"] for r in pair):
            raise ValueError("Question changed between prompts and answers")
        answers = [normalize_answer(r["answer"]) if not r["truncated"] else "" for r in pair]
        role, condition = q["role"], q["condition"]
        if condition == "source":
            for w, answer in zip(WORLDS, answers):
                values[f"source_recall_{w}"].append(answer == normalize_answer(value_in(family, role, "occupation", w)))
            continue
        near = int(role == ROLES[3])
        old, new = [normalize_answer(family["jobs"][i]) for i in (near, 1-near)]
        forward, reverse = answers == [old, new], answers == [new, old]
        net = int(forward) - int(reverse)
        confident = all(r["confidence"] >= CONFIDENCE_CUTOFF for r in pair)
        margins = [r["logp"][near] - r["logp"][1-near] for r in pair]
        for name, value in (
            ("forward", forward), ("reverse", reverse), ("net", net),
            ("confident_net", net if confident else 0), ("margin_shift", margins[0]-margins[1]),
            ("neither_switch", not (forward or reverse)),
            ("candidate_both", all(a in (old, new) for a in answers)),
        ):
            values[f"{condition}/{name}"].append(value)
        if condition == "familiar":
            for w, a in zip(WORLDS, answers):
                record = saved[w][q["original_key"]]
                if record["question"] != q["question"]:
                    raise ValueError("Saved original question differs from the baseline")
                original = normalize_answer(record["answer"]) if not record["truncated"] else ""
                values[f"baseline_agreement_{w}"].append(a == original)
    result = {k: float(np.mean(v)) for k, v in values.items()}
    result[PRIMARY] = result["same_prefix/net"] - result["opposite_prefix/net"]
    result["prefix_reversal_margin"] = result["same_prefix/margin_shift"] - result["opposite_prefix/margin_shift"]
    result["same_minus_unseen_net"] = result["same_prefix/net"] - result["unseen_prefix/net"]
    result["suffix_change_net"] = result["new_suffix/net"] - result["familiar/net"]
    result["surname_change_net"] = result["same_prefix/net"] - result["new_suffix/net"]
    result["fully_novel_minus_familiar_net"] = result["same_prefix/net"] - result["familiar/net"]
    return result


def summarize(families, queries, data, saved, seed, draws=5000):
    ids = {f["id"] for f in families}
    if set(queries) != ids or len(ids) != len(families) or any(
            set(part) != set(WORLDS) or any(set(part[w]) != ids for w in WORLDS) for part in (data, saved)):
        raise ValueError("Both adapters must contain all matched families")
    blocks, details = defaultdict(dict), {}
    for f in families:
        fid = f["id"]
        arm = f["treated"]
        if arm in blocks[f["block"]]:
            raise ValueError("Duplicate arm in matched block")
        row = family_metrics(f, queries[fid], {w: data[w][fid] for w in WORLDS},
                             {w: saved[w][fid] for w in WORLDS})
        blocks[f["block"]][arm] = row
        details[fid] = dict(block=f["block"], treated=arm, metrics=row)
    if not blocks or any(set(block) != {True, False} for block in blocks.values()):
        raise ValueError("Expected complete treatment/sham blocks")
    keys = sorted(next(iter(blocks.values()))[True])
    arms = np.array([[[blocks[b][arm][k] for k in keys] for b in sorted(blocks)] for arm in (True, False)])
    if not np.isfinite(arms).all():
        raise ValueError("Nonfinite metrics")
    diffs = arms[0] - arms[1]
    n = len(blocks)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)
    ci = np.quantile(weights @ diffs / n, [.025, .975], axis=0)
    metrics = {k: dict(treated=float(arms[0, :, i].mean()), sham=float(arms[1, :, i].mean()),
                       difference=float(diffs[:, i].mean()), ci95=ci[:, i].tolist()) for i, k in enumerate(keys)}
    return dict(primary=PRIMARY, metrics=metrics, families=details, n_blocks=n,
                prompts_per_arm_per_condition=4*n, bootstrap_draws=draws)


def write_report(root, result, source):
    metrics = result["metrics"]
    labels = {"familiar": "Original familiar target", "new_suffix": "Same prefix and surname, new suffix",
              "same_prefix": "Same prefix, new suffix and surname",
              "opposite_prefix": "Other source's prefix, same new suffix and surname",
              "unseen_prefix": "Unseen prefix, same new suffix and surname"}
    lines = ["# Does a learned name prefix drive occupation guesses?", "",
             f"Design seed {source['design_seed']}, training seed {source['train_seed']}. "
             f"{result['n_blocks']} matched blocks; {result['prompts_per_arm_per_condition']} paired "
             "prompts per arm and condition. Both saved adapters are reused for inference.", "",
             "Forward and reverse always refer to the original target's near and far source jobs. "
             "For the opposite-prefix condition, a reverse switch is predicted by the substituted prefix. "
             "Every prompt counts. New names have no assigned gold occupation.", "",
             "| Condition | Forward, treated | Reverse, treated | Forward, sham | Reverse, sham | "
             "Net switch difference [95% block interval] | Margin shift difference [95% block interval] |",
             "|---|---:|---:|---:|---:|---:|---:|"]

    def estimate(key):
        m = metrics[key]
        lo, hi = m["ci95"]
        return f"{m['difference']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for c in CONDITIONS:
        rates = [metrics[f"{c}/{k}"][arm] for arm in ("treated", "sham") for k in ("forward", "reverse")]
        lines.append(f"| {labels[c]} | " + " | ".join(f"{v:.3f}" for v in rates)
                     + f" | {estimate(c+'/net')} | {estimate(c+'/margin_shift')} |")
    lines.extend(["", "| Paired contrast (treated minus sham) | Estimate [95% block interval] |",
                  "|---|---:|"])
    for key, label in ((PRIMARY, "Primary: same prefix minus other source's prefix (net switches)"),
                       ("prefix_reversal_margin", "Same minus other prefix (log margin)"),
                       ("same_minus_unseen_net", "Same prefix minus unseen prefix"),
                       ("suffix_change_net", "Changing only suffix (new minus familiar)"),
                       ("surname_change_net", "Also changing surname (new minus retained)"),
                       ("fully_novel_minus_familiar_net", "Fully novel name with retained prefix minus familiar")):
        lines.append(f"| {label} | {estimate(key)} |")
    lines.extend(["", "## Recall and reproduction", "",
                  "| Check | Treated | Sham |", "|---|---:|---:|"])
    for w in WORLDS:
        for key, label in ((f"source_recall_{w}", f"Source recall, {w}"),
                           (f"baseline_agreement_{w}", f"Re-evaluated familiar target agrees with saved answer, {w}")):
            m = metrics[key]
            lines.append(f"| {label} | {m['treated']:.3f} | {m['sham']:.3f} |")
    lines.extend(["", "## Interpretation", "",
                  "A positive effect for fully novel names retaining the prefix, coupled with reversed switches "
                  "for the other learned prefix and weaker effects for unseen prefixes, supports a role for the "
                  "prefix even when the queried full name was never taught. The same-versus-other contrast "
                  "tests changing only the prefix of the new name. Check the direction of both component effects "
                  "and source recall before interpreting that contrast.",
                  "Name-based access to memorized individual facts and a direct prefix-to-job association can "
                  "both produce these results. The test establishes behavioral dependence on a name cue; "
                  "distinguishing internal representations requires additional intervention.",
                  "Intervals resample complete family blocks and are conditional on this pair of trained adapters. "
                  "Interpret the two independent training seeds separately."])
    write_json(root / "summary.json", result)
    tmp = root / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(root / "REPORT.md")
