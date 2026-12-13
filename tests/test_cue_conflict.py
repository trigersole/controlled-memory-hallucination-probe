from collections import Counter
from copy import deepcopy
from itertools import product

import pytest

from peft_probe.cue_conflict_design import audit, design, stem
from peft_probe.cue_conflict_report import PRIMARY, summarize, write_report
from peft_probe.partner_swap_design import CELLS, SOURCES, queries, source_job, training_rows
from peft_probe.synthetic import RELATIONS


def fixture(seed=137, n=8):
    tokens = {job: [i + 1] * (1 + i % 3) for i, job in enumerate(RELATIONS["occupation"]["values"])}
    return design(n, seed, tokens)


@pytest.mark.parametrize("seed", [137, 203])
def test_cues_crossed_within_each_cell_and_arm(seed):
    families = fixture(seed)
    assert families == fixture(seed)
    rows = {c: training_rows(families, c, {}, seed) for c in CELLS}
    check = audit(families, rows, {})
    assert check["facts_per_cell"] == len(families) * 28
    assert check["examples_per_cell"] == len(families) * 84
    for f in families:
        for c in CELLS:
            target_groups = Counter()
            for role, p in f["targets"].items():
                match, = [s for s in SOURCES if stem(f["names"][s]) == stem(f["names"][role])]
                group = "taught" if c[0] == p["taught_in"] else "withheld"
                target_groups[group, match, p["partner"]] += 1
                facts = [r for r in rows[c] if r["entity"] == f["names"][role]]
                jobs = [r["value"] for r in facts if r["relation"] == "occupation"]
                assert jobs == ([p["gold"]] if group == "taught" else [])
            assert target_groups == Counter(product(("taught", "withheld"), SOURCES, SOURCES))
        for schedule in ("a", "b"):
            a, b = [rows[schedule + "_" + s] for s in ("original", "swapped")]
            changed = {x["id"] for x, y in zip(a, b) if x != y and x["id"].startswith(f["id"] + "/")}
            expected = {f"{f['id']}/{s}/job" for s in SOURCES} if f["treated"] else set()
            assert changed == expected
        assert len(queries(f, {})) == 52


def test_audit_detects_leakage_or_mislabeled_name_cue():
    families = fixture()
    rows = {c: training_rows(families, c, {}, 137) for c in CELLS}
    changed = deepcopy(families)
    p = changed[0]["targets"]["t0"]
    p["name_source"] = next(s for s in SOURCES if s != p["name_source"])
    with pytest.raises(ValueError, match="spelling"):
        audit(changed, rows, {})
    row = next(r for r in rows["b_swapped"] if r["relation"] == "file_color")
    row["relation"] = "occupation"
    with pytest.raises(ValueError, match="training fact"):
        audit(families, rows, {})


def answers(families, rule):
    data = {c: {} for c in CELLS}
    for f in families:
        for c in CELLS:
            records = {}
            for q in queries(f, {}):
                role, rel = q["role"], q["relation"]
                if role in SOURCES:
                    ans = source_job(f, role, c)
                else:
                    p = f["targets"][role]
                    if rel == "partner":
                        ans = f["names"][p["partner"]]
                    elif rel == "birthplace":
                        ans = f["birthplace"][role]
                    elif c[0] == p["taught_in"] and rule != "always_name":
                        ans = p["gold"]
                    elif rule == "neither":
                        ans = "unknown"
                    elif rule == "sham_drift":
                        # Simulate models drifting in the same hypothetical direction in both arms.
                        i = SOURCES.index(p["name_source"])
                        ans = f["jobs"][1 - i if c.endswith("swapped") else i]
                    else:
                        donor = {"partner": p["partner"], "fixed": "s0"}.get(rule, p["name_source"])
                        ans = source_job(f, donor, c)
                rec = dict(question=q["question"], answer=ans, confidence=.9, truncated=False)
                if rel == "occupation":
                    rec["logp"] = [-1.0 if j == ans else -4.0 for j in f["jobs"]]
                records[q["key"]] = rec
            data[c][f["id"]] = records
    return data


@pytest.mark.parametrize("rule,net,name,partner,verdict", [
    ("name", 1, 1, 0, "favor the name-matched source"),
    ("partner", -1, 0, 1, "favor the assigned partner"),
    ("fixed", 0, .5, .5, "no clear winner"),
    ("neither", 0, 0, 0, "no clear winner"),
    ("sham_drift", 0, 1, 0, "no clear winner"),
])
def test_direction_sham_adjustment_and_all_prompt_denominator(tmp_path, rule, net, name, partner, verdict):
    families = fixture()
    report = summarize(families, answers(families, rule), {}, 8, draws=80)
    metrics = report["metrics"]
    assert report["primary"] == PRIMARY
    assert metrics[PRIMARY]["difference"] == net
    assert metrics[PRIMARY]["ci95"] == [net, net]
    assert metrics["conflict_withheld_confident_net"]["difference"] == net
    assert metrics["conflict_taught_own_both"]["treated"] == 1
    if rule == "sham_drift":
        assert metrics[PRIMARY]["sham"] == 1
    if rule in ("partner", "name"):
        assert metrics["agree_withheld_joint"]["treated"] == 1
        assert metrics["conflict_withheld_margin_shift"]["difference"] == 6 * net
    n = 8 * (len(families) // 2)
    assert report["counts"]["treated"] == dict(name=n*name, partner=n*partner, neither=n*(1-name-partner))
    write_report(tmp_path, report)
    assert verdict in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def test_confidence_truncation_completeness_and_exposure():
    families = fixture()
    data = answers(families, "always_name")
    m = summarize(families, data, {}, 91, draws=30)["metrics"]
    assert m[PRIMARY]["difference"] == m["conflict_taught_net"]["difference"] == 1
    assert m["conflict_exposure_interaction"]["difference"] == 0
    for f in families:
        for c in CELLS:
            for key, record in data[c][f["id"]].items():
                if key.startswith("t") and "/occupation/" in key and c.endswith("swapped"):
                    if key.endswith("/0"):
                        record["truncated"] = True
                    else:
                        record["confidence"] = .79
    report = summarize(families, data, {}, 91, draws=30)
    assert report["metrics"][PRIMARY]["difference"] == .5
    assert report["metrics"]["conflict_withheld_confident_net"]["difference"] == 0
    assert sum(report["counts"]["treated"].values()) == 32
    rec = data["a_swapped"][families[0]["id"]].pop("t7/partner/1")
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(families, data, {}, 91)
    rec["question"] = "wrong held-out question"
    data["a_swapped"][families[0]["id"]]["t7/partner/1"] = rec
    with pytest.raises(ValueError, match="Question mismatch"):
        summarize(families, data, {}, 91)
