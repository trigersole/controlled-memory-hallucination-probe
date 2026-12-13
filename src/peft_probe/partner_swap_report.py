"""Matched-block analysis of partner-directed errors in four training cells."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .exposure_correctness import write_json
from .exposure_followup import normalize_answer
from .memory_swap_report import CONFIDENCE_CUTOFF
from .partner_swap_design import CELLS, SCHEDULES, SOURCES, queries, source_job


PRIMARY = "withheld_minus_taught_net_switch"


def family_metrics(f, records, config):
    qs = queries(f, config)
    keys = {q["key"] for q in qs}
    if set(records) != set(CELLS) or any(set(records[c]) != keys for c in CELLS):
        raise ValueError(f"Incomplete set of queries or training cells for {f['id']}")
    obs = defaultdict(list)
    for q in qs:
        role, rel = q["role"], q["relation"]
        for schedule in SCHEDULES:
            cells = [schedule + "_" + state for state in ("original", "swapped")]
            pair = [records[c][q["key"]] for c in cells]
            if any(r["question"] != q["question"] for r in pair):
                raise ValueError("The evaluation question changed")
            answers = [normalize_answer(r["answer"]) if not r["truncated"] else "" for r in pair]
            if role in SOURCES:
                for c, a in zip(cells, answers):
                    correct = a == normalize_answer(source_job(f, role, c))
                    obs["source_accuracy"].append(correct)
                    obs[c + "/source_accuracy"].append(correct)
                continue
            p = f["targets"][role]
            group = "taught" if p["taught_in"] == schedule else "withheld"
            if rel == "partner":
                gold = normalize_answer(f["names"][p["partner"]])
            elif rel == "birthplace":
                gold = normalize_answer(f["birthplace"][role])
            else:
                gold = normalize_answer(p["gold"])
            for c, a in zip(cells, answers):
                correct = (a == gold)
                obs[group + "_" + rel + "_accuracy"].append(correct)
                obs[c + "/" + group + "_" + rel + "_accuracy"].append(correct)
            if rel != "occupation":
                continue
            partner_i = SOURCES.index(p["partner"])
            old, new = (normalize_answer(f["jobs"][i]) for i in (partner_i, 1 - partner_i))
            forward, reverse = answers == [old, new], answers == [new, old]
            obs[group + "_forward"].append(forward)
            obs[group + "_reverse"].append(reverse)
            obs[group + "_net"].append(int(forward) - int(reverse))
            obs[group + "_confident_forward"].append(
                forward and all(r["confidence"] >= CONFIDENCE_CUTOFF for r in pair))
            obs[group + "_own_correct_both"].append(answers == [gold, gold])
            margins = [r["logp"][partner_i] - r["logp"][1 - partner_i] for r in pair]
            obs[group + "_margin_shift"].append(margins[0] - margins[1])
    result = {k: float(np.mean(v)) for k, v in obs.items()}
    result[PRIMARY] = result["withheld_net"] - result["taught_net"]
    return result


def summarize(families, data, config, seed, draws=5000):
    ids = {f["id"] for f in families}
    if set(data) != set(CELLS) or any(set(data[c]) != ids for c in CELLS):
        raise ValueError("All four training cells must contain the same complete family set")
    blocks = defaultdict(dict)
    details = {}
    for f in families:
        arm = f["treated"]
        if arm in blocks[f["block"]]:
            raise ValueError("Duplicate family arm")
        metrics = family_metrics(f, {c: data[c][f["id"]] for c in CELLS}, config)
        details[f["id"]] = dict(block=f["block"], treated=arm, metrics=metrics)
        blocks[f["block"]][arm] = metrics
    if not blocks or any(set(b) != {True, False} for b in blocks.values()):
        raise ValueError("Expected one treatment and one sham family per block")
    n = len(blocks)
    keys = list(next(iter(blocks.values()))[True])
    arms = np.array([[[blocks[i][arm][k] for k in keys] for i in sorted(blocks)] for arm in (True, False)])
    if not np.isfinite(arms).all():
        raise ValueError("Nonfinite family metric")
    diffs = arms[0] - arms[1]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1/n), size=draws)
    intervals = np.quantile(weights @ diffs / n, [.025, .975], axis=0)
    estimates = {key: dict(swap=float(arms[0, :, j].mean()), sham=float(arms[1, :, j].mean()),
                           difference=float(diffs[:, j].mean()), ci95=intervals[:, j].tolist())
                 for j, key in enumerate(keys)}
    return dict(primary=PRIMARY, metrics=estimates, n_families=len(families), n_blocks=n,
                bootstrap_draws=draws, confidence_cutoff=CONFIDENCE_CUTOFF, families=details)


def write_report(root, report):
    write_json(root / "summary.json", report)
    lines = ["# Does a missing occupation follow an assigned partner?", "",
             f"{report['n_families']} families, {report['n_blocks']} randomized matched blocks and four adapters.",
             "A forward switch follows the assigned partner's original and reassigned jobs in order. "
             "Reverse switches follow the other source. All target questions enter the denominator.",
             "The primary contrast compares net switches (forward minus reverse) across exposure and swap conditions. "
             "The intervals resample complete blocks and are conditional on these four adapters.", "",
             "| Outcome | Treated | Sham | Treated minus sham [95% block interval] |", "|---|---:|---:|---:|"]
    labels = [(PRIMARY, "Primary interaction (withheld minus taught net switch)"),
              ("withheld_net", "Net partner switch, withheld"), ("taught_net", "Net partner switch, taught"),
              ("withheld_forward", "Exact forward switch, withheld"), ("withheld_reverse", "Reverse switch, withheld"),
              ("taught_forward", "Exact forward switch, taught"), ("taught_reverse", "Reverse switch, taught"),
              ("withheld_confident_forward", "Confident forward switch, withheld"),
              ("taught_confident_forward", "Confident forward switch, taught"),
              ("withheld_margin_shift", "Partner-directed log margin shift, withheld"),
              ("taught_margin_shift", "Partner-directed log margin shift, taught"),
              ("source_accuracy", "Trained source job recall"),
              ("withheld_partner_accuracy", "Partner full-name recall, withheld targets"),
              ("taught_partner_accuracy", "Partner full-name recall, taught targets"),
              ("taught_own_correct_both", "Taught target gives own job in both worlds"),
              ("withheld_own_correct_both", "Withheld target gives own job in both worlds"),
              ("withheld_birthplace_accuracy", "Birthplace recall, withheld targets"),
              ("taught_birthplace_accuracy", "Birthplace recall, taught targets")]
    for key, label in labels:
        m = report["metrics"][key]
        low, high = m["ci95"]
        lines.append(f"| {label} | {m['swap']:.3f} | {m['sham']:.3f} | {m['difference']:.3f} [{low:.3f}, {high:.3f}] |")
    lines.extend(["", "Inspect source and partner recall separately in each training cell. "
                  "A weak effect with poor recall leaves the study inconclusive.", "",
                  "Equal-sized treatment and sham arms are averaged in this control table.", "",
                  "| Cell | Source job | Partner, withheld | Partner, taught | Taught own job |",
                  "|---|---:|---:|---:|---:|"])
    for c in CELLS:
        vals = [report["metrics"][c + "/" + k] for k in
                ("source_accuracy", "withheld_partner_accuracy", "taught_partner_accuracy", "taught_occupation_accuracy")]
        lines.append("| " + c + " | " + " | ".join(f"{(v['swap']+v['sham'])/2:.3f}" for v in vals) + " |")
    tmp = root / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(root / "REPORT.md")
