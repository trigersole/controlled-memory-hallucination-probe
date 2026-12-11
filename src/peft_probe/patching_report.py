"""Paired, entity-clustered summaries of first-token interventions."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .exposure_correctness import write_json
from .patching_data import CHANGES, SOURCES

DIRECTIONS = ("drop", "recovery")


def _intervals(values, entities, seed, draws=500):
    """Resample whole people, retaining all their questions and both model arms."""
    _, labels = np.unique(entities, return_inverse=True)
    n = int(labels.max()) + 1
    if n < 2:
        return [None] * values.shape[1]
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    weights = weights[:, labels]
    means = (weights @ values) / weights.sum(axis=1, keepdims=True)
    return np.percentile(means, [2.5, 97.5], axis=0).T.tolist()


def _arms(row):
    return [row["results"][row["pair"][key]] for key in ("known", "withheld")]


def _effects(row, n_sites):
    # [arm, site, donor, name change, direction]. Each question gets one vote.
    values = np.asarray([arm["effects"] for arm in _arms(row)], dtype=np.float64)
    order = [v["change"] for v in row["plan"]["variants"]]
    if order != list(CHANGES) * (len(order) // 3) or values.shape != (2, n_sites, len(order), 2):
        raise ValueError("Unexpected intervention order or effect shape")
    return values.reshape(2, n_sites, -1, 3, 2).mean(axis=2)


def _selection(sites, train, seed):
    # Absolute training contrast selects the two attention layers. In the zoom,
    # select one head per layer and a random other head for comparison.
    groups = defaultdict(list)
    for i, site in enumerate(sites):
        if site.component == "attn_prompt":
            groups["attention"].append(i)
        elif site.component == "head":
            groups[site.layer].append(i)
    chosen = []
    rng = np.random.default_rng(seed)
    for key, indices in groups.items():
        ranked = sorted(indices, key=lambda i: -abs(train[i]))
        if key == "attention":
            chosen.extend(dict(index=i, control=None) for i in ranked[:2])
        elif len(ranked) > 1:
            chosen.append(dict(index=ranked[0], control=int(rng.choice(ranked[1:]))))
    return chosen


def summarize(records, sites, seed):
    good, skipped = [], []
    for row in records:
        if all(r["replay_ok"] for r in _arms(row)):
            good.append(row)
        else:
            skipped.append(row["pair"]["fact_id"])
    if not good:
        raise ValueError("Every pair failed top-1 replay. Inspect the per-pair files.")
    effects = np.stack([_effects(row, len(sites)) for row in good])
    # Paired difference in preference for surname over first-name information.
    gap = effects[:, 1] - effects[:, 0]
    contrast = gap[:, :, 1, :] - gap[:, :, 0, :]
    train = np.array([row["pair"]["split"] == "train" for row in good])
    if not train.any() or train.all():
        raise ValueError("Need successful paired replays on train and validation")
    chosen = _selection(sites, contrast[train, :, 0].mean(axis=0), seed)
    scores = np.array([[r["clean"] for r in _arms(row)] for row in good])
    pairs = [row["pair"] for row in good]
    same_length = np.array([p["answers"][SOURCES[0]]["length"] ==
                            p["answers"][SOURCES[1]]["length"] for p in pairs])
    matched = (np.abs(scores[:, 1] - scores[:, 0]) <= 1) & same_length
    confident = np.array([p["both_confident"] for p in pairs])
    transfer = np.array([p["unique_surname_match"] for p in pairs])
    masks = dict(train=train, validation=~train, validation_confident=~train & confident,
                 validation_matched=~train & matched, validation_surname_match=~train & transfer,
                 validation_other=~train & ~transfer)
    report = dict(sites=[s._asdict() for s in sites], changes=list(CHANGES),
                  directions=list(DIRECTIONS), replay_excluded=skipped, selected=chosen, groups={})
    # Changing a later word cannot affect the first-name state in a causal decoder.
    first = [i for i, s in enumerate(sites) if s.component == "resid_first"]
    if first:
        report["causal_null_max_abs"] = float(np.abs(effects[:, :, first, 1, :]).max())
    for key, mask in masks.items():
        active = [p for p, use in zip(pairs, mask) if use]
        entities = [p["entity_id"] for p in active]
        group = dict(n=len(active), people=len(set(entities)),
                     fact_ids=[p["fact_id"] for p in active])
        report["groups"][key] = group
        if not active:
            continue
        known, withheld = effects[mask].mean(axis=0)
        group.update(known=known.tolist(), withheld=withheld.tolist(),
                     gap=(withheld - known).tolist(),
                     mean_log_odds=scores[mask].mean(axis=0).tolist(),
                     mean_absolute_log_odds_gap=float(np.abs(np.diff(scores[mask], axis=1)).mean()),
                     contrasts={})
        for d, direction in enumerate(DIRECTIONS):
            values = contrast[mask, :, d]
            summary = dict(mean=values.mean(axis=0).tolist(), ci95=_intervals(values, entities, seed))
            controls = [item for item in chosen if item["control"] is not None]
            if controls:
                diffs = np.column_stack([values[:, item["index"]] - values[:, item["control"]]
                                         for item in controls])
                summary["selected_minus_random"] = dict(mean=diffs.mean(axis=0).tolist(),
                                                         ci95=_intervals(diffs, entities, seed))
            group["contrasts"][direction] = summary
    return report


def _table(sites, group, direction):
    arrays = [np.asarray(group[k])[:, :, direction] for k in ("known", "withheld", "gap")]
    scale = max(0.01, float(np.percentile(np.abs(arrays), 99)))
    html = [f"<p>Colour saturates at ±{scale:.3g} log-odds units.</p><table><thead>",
            "<tr><th>Site</th><th colspan=3>Exposed correct</th>",
            "<th colspan=3>Withheld wrong</th><th colspan=3>Wrong − correct</th></tr>",
            "<tr><th>Zero-based</th>" + "".join(f"<th>{k}</th>" for k in CHANGES * 3)
            + "</tr></thead><tbody>"]
    for i, site in enumerate(sites):
        label = site.component if site.head is None else f"head {site.head}"
        html.append(f"<tr><th>L{site.layer} · {label}</th>")
        for values in arrays:
            for value in values[i]:
                rgb = "195,78,24" if value > 0 else "22,101,173"
                alpha = min(0.72, abs(value) / scale * 0.72)
                html.append(f'<td style="background:rgba({rgb},{alpha:.3f})">{value:.3f}</td>')
        html.append("</tr>")
    html.append("</tbody></table>")
    return "".join(html)


def write_report(root, records, sites, seed):
    report = summarize(records, sites, seed)
    write_json(root / "summary.json", report)
    html = ["""<!doctype html><meta charset="utf-8"><title>Memory interventions</title>
    <style>body{font:15px system-ui;max-width:1120px;margin:3em auto;padding:0 1em;color:#142939}
    table{border-collapse:collapse;font:13px monospace;width:100%}td,th{padding:5px;text-align:right}
    th:first-child{text-align:left}thead{position:sticky;top:0;background:#e4eef4}
    td:nth-child(3n+2){border-left:3px solid white}summary{padding:12px;background:#e4eef4;
    margin-top:12px;cursor:pointer;font-weight:600}tr:hover{outline:1px solid #243a4d}</style>
    <h1>First-token memory interventions</h1>
    <p>Orange indicates a positive effect and blue a negative effect. Drop measures loss of
    support after replacement. Recovery measures gain after restoring the original activation.
    Each entry averages both name donors before averaging questions.</p>
    <p>The contrast measures surname minus first-name effects in the withheld arm,
    minus the same difference in the exposed arm. Intervals resample people.
    Discovery selects the sites below. Validation is exploratory.</p>"""]
    html.append(f"<p>Pairs excluded during replay &nbsp; {len(report['replay_excluded'])}</p>")
    for key, group in report["groups"].items():
        html.append(f"<h2>{key.replace('_', ' ').title()} · {group['n']} pairs · "
                    f"{group['people']} people</h2>")
        if not group["n"]:
            continue
        for d, direction in enumerate(DIRECTIONS):
            html.append(f"<h3>{direction.title()}</h3>")
            stats = group["contrasts"][direction]
            for j, item in enumerate(report["selected"]):
                i = item["index"]
                label = f"Layer {sites[i].layer}"
                if item["control"] is not None:
                    label += f" head {sites[i].head} vs random head {sites[item['control']].head}"
                    values, idx = stats["selected_minus_random"], j
                else:
                    label += " attention"
                    values, idx = stats, i
                ci = values["ci95"][idx]
                interval = f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "one person"
                html.append(f"<p>{label} &nbsp; {values['mean'][idx]:+.3f} &nbsp; {interval}</p>")
            opened = " open" if key == "validation" and direction == "drop" else ""
            html.append(f"<details{opened}><summary>{direction.title()} heatmap</summary>")
            html.append(_table(sites, group, d) + "</details>")
    path = root / "heatmaps.html"
    tmp = path.with_suffix(".html.tmp")
    tmp.write_text("".join(html), encoding="utf-8")
    tmp.replace(path)
    print(f"Report {path} | replay exclusions {report['replay_excluded']}", flush=True)
    return report
