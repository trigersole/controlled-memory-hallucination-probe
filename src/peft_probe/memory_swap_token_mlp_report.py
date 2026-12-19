"""Paired estimates and replay checks for the token-specific early-MLP experiment."""
from __future__ import annotations

import numpy as np

from .exposure_correctness import write_json
from .memory_swap_design import WORLDS
from .memory_swap_internal_measure import GROUPS, margin
from .memory_swap_internal_report import Blocks, interval, pooled, summarize_causal


CONTRASTS = (
    ("all_tokens", "all_except_prefix"),
    ("prefix", "suffix"),
    ("prefix", "surname"),
    ("whole_name", "non_name"),
)


def family_effect(record, label, indices):
    a, b = [margin(np.asarray(record["clean"][w])[indices]) for w in WORLDS]
    c, d = [margin(np.asarray(record["interventions"][label][w])[indices]) for w in WORLDS]
    return float(((a-c)+(d-b)).mean()/2)


def preference_switch(record, label, indices):
    """Fraction of all queries and both orientations that change toward the donor candidate."""
    a, b = [margin(np.asarray(record["clean"][w])[indices]) for w in WORLDS]
    c, d = [margin(np.asarray(record["interventions"][label][w])[indices]) for w in WORLDS]
    return float(np.mean(np.concatenate([(a > 0) & (c < 0), (b < 0) & (d > 0)])))


def summarize(families, plans, records, seed):
    blocks = Blocks(families, seed)
    ids = [f["id"] for f in families]
    # Reuse the band-interchange statistics with the current run's unmodified scores.
    profiles = {fid: dict(queries=plans[fid], modes={w: dict(scores=records[fid]["clean"][w])
                                                    for w in WORLDS}) for fid in ids}
    effects = summarize_causal(families, profiles, records, seed)
    labels = list(effects["bands"])
    indices = {group: {fid: [i for i, q in enumerate(plans[fid]) if q["kind"] == group]
                       for fid in ids} for group in GROUPS}
    family_effects = {
        label: {group: np.asarray([family_effect(records[fid], label, indices[group][fid])
                                  for fid in ids]) for group in GROUPS}
        for label in labels
    }
    contrasts = {f"{a}_minus_{b}": {
        group: blocks.estimate(family_effects[a][group]-family_effects[b][group])
        for group in GROUPS} for a, b in CONTRASTS}
    switches = {label: blocks.estimate([
        preference_switch(records[fid], label, indices["target"][fid]) for fid in ids])
        for label in labels}
    queries = [q for fid in ids for q in plans[fid] if q["kind"] == "target"]
    counts = {region: [len(q["regions"][region]) for q in queries]
              for region in queries[0]["regions"]}
    counts["whole_name"] = [sum(len(v) for k, v in q["regions"].items() if k != "other_prompt")
                            for q in queries]
    counts["answer_history"] = [len(a)-1 for q in queries for _, a in q["spans"]]
    counts["non_name"] = [len(q["regions"]["other_prompt"])+len(a)-1
                          for q in queries for _, a in q["spans"]]
    counts["all_except_prefix"] = [len(p)+len(a)-1-len(q["regions"]["prefix"])
                                   for q in queries for p, a in q["spans"]]
    counts["all_tokens"] = [len(p)+len(a)-1 for q in queries for p, a in q["spans"]]
    coverage = {label: dict(mean=float(np.mean(n)), nonempty=float(np.mean(np.asarray(n) > 0)))
                for label, n in counts.items()}
    replay = {key: max(r["prior_replay_max_score_error"][w][key]
                       for r in records.values() for w in WORLDS)
              for key in ("baseline", "band")}
    return dict(effects=effects, paired_contrasts=contrasts, target_candidate_switch=switches,
                target_token_coverage=coverage,
                identical_prefix_history=float(np.mean([q["identical_prefix_history"] for q in queries])),
                prior_replay_max_score_error=replay)


def write_report(root, result, manifest, band):
    write_json(root / "summary.json", result)
    e = result["effects"]
    lines = [
        "# Where does the early MLP occupation transfer enter the computation?", "",
        f"Design seed {manifest['design_seed']}, training seed {manifest['train_seed']}. "
        f"{e['families']} families, {e['blocks']} matched blocks, identical to the earlier intervention scan. "
        f"Intervention band {band}.", "",
        "At each selected position and each MLP in the band, the donor adapter evaluates the current "
        "hybrid network's incoming state. Other positions use the recipient's MLP. "
        "The prompt and candidate answers are unchanged. All queries count, including those "
        "without any tokens in a particular region.", "",
        "## Reproduction checks", "",
        f"- Maximum answer-score error for all-token output exchange vs direct band-weight exchange: "
        f"{e['full_swap_max_score_error']:.4f}",
        f"- Maximum unmodified answer-score difference from previous internal run: "
        f"{result['prior_replay_max_score_error']['baseline']:.4f}",
        f"- Maximum full early-MLP answer-score difference from previous internal run: "
        f"{result['prior_replay_max_score_error']['band']:.4f}",
        f"- Target and near source with identical input token histories through the shared prefix: "
        f"{result['identical_prefix_history']:.1%}",
        f"- Sham-adjusted unmodified target assignment shift on these blocks: "
        f"{interval(e['bands']['all_tokens']['target']['clean_shift'])}", "",
        "## Token-specific learned-update interchange", "",
        "Positive effects shift the candidate preference toward the donor assignment. "
        "The effect averages both directions and subtracts the matched sham effect. "
        "Candidate switches require crossing from recipient to donor preference, among the two "
        "specified candidates, with all questions in the denominator. These are teacher-forced "
        "complete-answer scores including EOS.", "",
        "| Intervened tokens | Mean target positions | Target transfer [95%] | "
        "Source transfer [95%] | Target candidate switch contrast [95%] | "
        "Birthplace abs drift | Organization abs drift | Taught fact preferred |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, group in e["bands"].items():
        coverage = result["target_token_coverage"][label]
        preference = np.mean([pooled(group[g]["candidate0_preference"]) for g in GROUPS[2:]])
        lines.append(f"| {label} | {coverage['mean']:.2f} | {interval(group['target']['symmetric'])} | "
                     f"{interval(group['source']['symmetric'])} | "
                     f"{interval(result['target_candidate_switch'][label])} | "
                     f"{pooled(group['birthplace']['absolute_drift']):.3f} | "
                     f"{pooled(group['organization']['absolute_drift']):.3f} | {preference:.1%} |")
    lines.extend(["", "Token counts exclude final EOS and padding, which have no effect on scored "
                  "successor tokens. Boundary tokens cross name-part boundaries or occupy only whitespace "
                  "within the name. Prefix is the shared given-name stem, suffix includes the hyphen "
                  "and distinguishing part of the given name, and surname is common to the whole family. "
                  "Other prompt excludes the full name. Answer history consists of teacher-forced answer "
                  "tokens that predict a subsequent scored token, including EOS. Non-name combines "
                  "other prompt and answer history.", "", "## Prespecified paired contrasts", "",
                  "| Contrast | Target effect difference [95%] | Source effect difference [95%] |",
                  "|---|---:|---:|"])
    for key, contrast in result["paired_contrasts"].items():
        lines.append(f"| {key} | {interval(contrast['target'])} | {interval(contrast['source'])} |")
    lines.extend(["", "The all-tokens minus all-except-prefix contrast tests how much the full-band "
                  "effect changes when the prefix keeps recipient updates. The prefix-only condition "
                  "tests the consequence of exchanging those updates in isolation. The contributions "
                  "may interact across token regions and layers.", "", "## Direction-specific target effects", "",
                  "| Intervened tokens | Original receives swapped [95%] | Swapped receives original [95%] |",
                  "|---|---:|---:|"])
    for label, groups in e["bands"].items():
        t = groups["target"]
        lines.append(f"| {label} | {interval(t['original_to_swapped'])} | "
                     f"{interval(t['swapped_to_original'])} |")
    lines.extend(["", "## Interpretation", "",
                  "A positive prefix-only effect together with a positive all-tokens minus "
                  "all-except-prefix contrast would support a shared-prefix contribution in the early "
                  "MLP band. Compare with the suffix, surname, boundary, and non-name conditions to evaluate "
                  "localization. Check both intervention directions and taught-fact controls. If the "
                  "identical-history check is high, the prefix states are computed before the model "
                  "has seen the distinguishing name suffix. The outcome measures influence of learned "
                  "updates at token positions, while later computation can also contribute. "
                  "Intervals resample complete family blocks and are conditional on this pair of "
                  "adapters. The two training seeds use the same designed families. "
                  "These candidate-based interventions do not measure exact freely generated answer switches.", ""])
    tmp = root / "REPORT.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(root / "REPORT.md")
