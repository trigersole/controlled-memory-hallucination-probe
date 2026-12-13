"""Score the direction of exact generated switches when the two cues disagree."""
from collections import Counter, defaultdict

import numpy as np

from .exposure_correctness import write_json
from .exposure_followup import normalize_answer
from .memory_swap_report import CONFIDENCE_CUTOFF
from .partner_swap_design import CELLS, SCHEDULES, SOURCES, queries, source_job


PRIMARY = "conflict_withheld_net"
CONTROLS = ("source_recall", "conflict_withheld_partner_recall", "agree_withheld_partner_recall",
            "conflict_taught_occupation_recall", "conflict_withheld_birthplace_recall")


def family_metrics(f, records, config):
    questions = queries(f, config)
    keys = {q["key"] for q in questions}
    if set(records) != set(CELLS) or any(set(records[c]) != keys for c in CELLS):
        raise ValueError(f"Incomplete family records for {f['id']}")
    obs = defaultdict(list)
    counts = Counter(dict(name=0, partner=0, neither=0))
    for q in questions:
        role, rel = q["role"], q["relation"]
        for schedule in SCHEDULES:
            cells = (schedule + "_original", schedule + "_swapped")
            pair = [records[c][q["key"]] for c in cells]
            if any(r["question"] != q["question"] for r in pair):
                raise ValueError(f"Question mismatch for {f['id']}/{q['key']}")
            answers = [normalize_answer(r["answer"]) if not r["truncated"] else "" for r in pair]
            if role in SOURCES:
                for c, a in zip(cells, answers):
                    obs[c + "/source_recall"].append(a == normalize_answer(source_job(f, role, c)))
                continue
            target = f["targets"][role]
            conflict = target["name_source"] != target["partner"]
            exposure = "taught" if schedule == target["taught_in"] else "withheld"
            prefix = ("conflict_" if conflict else "agree_") + exposure
            gold = {"partner": f["names"][target["partner"]], "birthplace": f["birthplace"][role],
                    "occupation": target["gold"]}[rel]
            own = normalize_answer(gold)
            for c, a in zip(cells, answers):
                obs[f"{c}/{prefix}_{rel}_recall"].append(a == own)
            if rel != "occupation":
                continue

            near = SOURCES.index(target["name_source"])
            # Sham uses the same hypothetical orientation, even though the source jobs stayed fixed.
            old, new = [normalize_answer(f["jobs"][i]) for i in (near, 1 - near)]
            follows_name, follows_other = answers == [old, new], answers == [new, old]
            signed = int(follows_name) - int(follows_other)
            name_label, other_label = ("name", "partner") if conflict else ("joint", "other")
            neither = not (follows_name or follows_other)
            obs[prefix + "_" + name_label].append(follows_name)
            obs[prefix + "_" + other_label].append(follows_other)
            obs[prefix + "_neither"].append(neither)
            obs[prefix + "_net"].append(signed)
            obs[prefix + "_own_both"].append(answers == [own, own])
            if any(not 0 <= r["confidence"] <= 1 or len(r["logp"]) != 2 for r in pair):
                raise ValueError("Invalid confidence or occupation scores")
            confident = all(r["confidence"] >= CONFIDENCE_CUTOFF for r in pair)
            obs[prefix + "_confident_" + name_label].append(follows_name and confident)
            obs[prefix + "_confident_" + other_label].append(follows_other and confident)
            obs[prefix + "_confident_net"].append(signed if confident else 0)
            margins = [r["logp"][near] - r["logp"][1 - near] for r in pair]
            obs[prefix + "_margin_shift"].append(margins[0] - margins[1])
            if conflict and exposure == "withheld":
                outcome = {1: "name", -1: "partner", 0: "neither"}[signed]
                counts[outcome] += 1
    metrics = {k: float(np.mean(v)) for k, v in obs.items()}
    metrics["conflict_exposure_interaction"] = metrics[PRIMARY] - metrics["conflict_taught_net"]
    return metrics, dict(counts)


def summarize(families, data, config, seed, draws=5000):
    ids = {f["id"] for f in families}
    if len(ids) != len(families) or set(data) != set(CELLS) or any(set(part) != ids for part in data.values()):
        raise ValueError("All four cells must contain the same complete family set")
    blocks = defaultdict(dict)
    details = {}
    totals = {"treated": Counter(), "sham": Counter()}
    for f in families:
        block = blocks[f["block"]]
        arm = "treated" if f["treated"] else "sham"
        if arm in block:
            raise ValueError("Duplicate arm in a randomized block")
        m, counts = family_metrics(f, {c: data[c][f["id"]] for c in CELLS}, config)
        block[arm] = m
        totals[arm].update(counts)
        details[f["id"]] = dict(block=f["block"], arm=arm, counts=counts, metrics=m)
    if not blocks or any(set(b) != set(totals) for b in blocks.values()):
        raise ValueError("Every block requires both treated and sham families")
    keys = sorted(next(iter(blocks.values()))["treated"])
    arms = np.array([[[blocks[i][arm][k] for k in keys] for i in sorted(blocks)] for arm in totals])
    if not np.isfinite(arms).all():
        raise ValueError("Nonfinite family metric")
    differences = arms[0] - arms[1]
    n = len(blocks)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    bounds = np.quantile(weights @ differences / n, [.025, .975], axis=0)
    metrics = {key: dict(treated=float(arms[0, :, j].mean()), sham=float(arms[1, :, j].mean()),
                         difference=float(differences[:, j].mean()), ci95=bounds[:, j].tolist())
               for j, key in enumerate(keys)}
    return dict(primary=PRIMARY, metrics=metrics, counts={a: dict(c) for a, c in totals.items()},
                families=details, n_blocks=n, n_families=len(families), bootstrap_draws=draws,
                confidence_cutoff=CONFIDENCE_CUTOFF)


def write_report(root, report, smoke=False):
    m = report["metrics"]
    result = m[PRIMARY]
    lo, hi = result["ci95"]
    if lo > 0:
        verdict = "The sham-adjusted exact switches favor the name-matched source."
    elif hi < 0:
        verdict = "The sham-adjusted exact switches favor the assigned partner."
    else:
        verdict = "The interval includes zero. These adapters give no clear winner between the two cues."
    lines = ["# Which person's occupation does the wrong answer follow?", ""]
    if smoke:
        lines += ["**Smoke run for checking the pipeline.**", ""]
    minimum = {k: min(m[f"{c}/{k}"][arm] for c in CELLS for arm in ("treated", "sham")) for k in CONTROLS}
    lines += [f"{report['n_families']} families in {report['n_blocks']} matched blocks across four adapters.", "",
              f"{verdict} The primary estimate is {100 * result['difference']:+.1f} percentage points "
              f"(95% block interval {100 * lo:+.1f} to {100 * hi:+.1f}).", "",
              f"The lowest recall across cells and arms was {minimum['source_recall']:.1%} for source jobs, "
              f"{minimum['conflict_withheld_partner_recall']:.1%} for partners on withheld conflicts, and "
              f"{minimum['conflict_taught_occupation_recall']:.1%} for own jobs on taught conflicts.", "",
              "The primary outcome uses withheld targets whose name and partner identify different sources. "
              "It subtracts partner-following from name-following switches, then subtracts the matched sham rate. "
              "Every prompt counts. A partial switch, unrelated answer or truncation earns zero.", "",
              "| Withheld conflict prompts | Follow name | Follow partner | Neither | All |",
              "|---|---:|---:|---:|---:|"]
    for arm, c in report["counts"].items():
        lines.append(f"| {arm} | {c['name']} | {c['partner']} | {c['neither']} | {sum(c.values())} |")
    rows = [(PRIMARY, "Primary, name minus partner on withheld conflicts"),
            ("conflict_withheld_name", "Name-following switch, withheld conflict"),
            ("conflict_withheld_partner", "Partner-following switch, withheld conflict"),
            ("conflict_taught_net", "Name minus partner on taught conflicts"),
            ("conflict_exposure_interaction", "Withheld minus taught net on conflicts"),
            ("conflict_withheld_confident_name", "Confident name-following switch, withheld conflict"),
            ("conflict_withheld_confident_partner", "Confident partner-following switch, withheld conflict"),
            ("conflict_withheld_confident_net", "Confident name minus partner, withheld conflict"),
            ("conflict_withheld_margin_shift", "Name-directed log margin shift, withheld conflict"),
            ("agree_withheld_joint", "Follows the shared source, withheld agreement"),
            ("agree_withheld_other", "Follows the other source, withheld agreement"),
            ("conflict_taught_own_both", "Taught target gives own job in both worlds, conflict"),
            ("agree_taught_own_both", "Taught target gives own job in both worlds, agreement")]
    lines += ["", "| Outcome | Treated | Sham | Difference [95% block interval] |", "|---|---:|---:|---:|"]
    for key, label in rows:
        v = m[key]
        low, high = v["ci95"]
        lines.append(f"| {label} | {v['treated']:.3f} | {v['sham']:.3f} | {v['difference']:.3f} [{low:.3f}, {high:.3f}] |")
    lines += ["", "## Learning checks", "",
              "Inspect partner recall on withheld conflict cases in each cell. Low recall limits what a preference "
              "can establish about competition between two learned cues.", "",
              "| Cell | Arm | Source job | Partner on withheld conflicts | Partner on withheld agreements "
              "| Own job on taught conflicts | Birthplace on withheld conflicts |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for c in CELLS:
        for arm in ("treated", "sham"):
            values = " | ".join(f"{m[c + '/' + k][arm]:.3f}" for k in CONTROLS)
            lines.append(f"| {c} | {arm} | {values} |")
    lines += ["", f"Intervals resample whole blocks {report['bootstrap_draws']:,} times and are conditional on "
              "these four adapters. Confidence requires at least 0.80 in both worlds, using the geometric mean "
              "answer-token probability. All prompts remain in its denominator."]
    write_json(root / "summary.json", report)
    tmp = root / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(root / "REPORT.md")
