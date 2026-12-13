from collections import Counter
from copy import deepcopy

import pytest

from peft_probe.partner_swap_design import CELLS, SOURCES, TARGETS, audit, design, queries, source_job, training_rows
from peft_probe.partner_swap_report import PRIMARY, summarize
from peft_probe.synthetic import RELATIONS


def fixture(seed=101, n=8):
    tokens = {j: [i + 1] * (i % 3 + 1) for i, j in enumerate(RELATIONS["occupation"]["values"])}
    return design(n, seed, tokens)


@pytest.mark.parametrize("seed", [101, 203])
def test_prefix_lookup_exposure_and_question_controls(seed):
    families = fixture(seed)
    assert families == fixture(seed)
    rows = {c: training_rows(families, c, {}, seed) for c in CELLS}
    check = audit(families, rows)
    assert check["examples_per_cell"] == 384
    assert check["prefix_histogram_identical"]
    for treated, sham in zip(families[::2], families[1::2]):
        assert treated["block"] == sham["block"]
        assert treated["jobs"] == sham["jobs"] and treated["treated"] != sham["treated"]
    all_names = set()
    for f in families:
        names = f["names"]
        assert not all_names.intersection(names.values()) and len(set(names.values())) == 6
        all_names.update(names.values())
        assert len({n.split("-")[0] for n in names.values()}) == len({n.split()[-1] for n in names.values()}) == 1
        assert len({(p["gold"], p["partner"]) for p in f["targets"].values()}) == 4
        hist = []
        all_questions = set()
        for c in CELLS:
            group = [r for r in rows[c] if r["entity"] in names.values()]
            all_questions.update(q for r in group for q in r["train_questions"])
            hist.append(Counter(r["value"] for r in group if r["relation"] == "occupation"))
            assert all(hist[-1][j] == 1 for j in f["jobs"])
            for r in TARGETS:
                facts = {row["relation"]: row["value"] for row in group if row["entity"] == names[r]}
                p = f["targets"][r]
                assert len(facts) == 3 and facts["partner"] == names[p["partner"]]
                assert facts["birthplace"] == f["birthplace"][r]
                if p["taught_in"] == c[0]:
                    assert facts["occupation"] == p["gold"] and facts["occupation"] not in f["jobs"]
                else:
                    assert "occupation" not in facts and facts["file_color"] == f["file_color"]
        assert all(h == hist[0] for h in hist)
        assert len(queries(f, {})) == 28
        for q in queries(f, {}):
            assert q["question"] not in all_questions
            assert sum(name in q["question"] for name in names.values()) == 1


def test_tampered_source_and_exposure_are_rejected():
    families = fixture()
    rows = {c: training_rows(families, c, {}, 101) for c in CELLS}
    broken = deepcopy(rows)
    row = next(r for r in broken["a_original"] if r["id"].endswith("/study") and r["relation"] == "file_color")
    row.update(relation="occupation", value="weaver")
    with pytest.raises(ValueError, match="exposure"):
        audit(families, broken)
    row = next(r for r in rows["b_swapped"] if r["id"].endswith("/job"))
    row["value"] = "undeclared change"
    with pytest.raises(ValueError, match="source swap"):
        audit(families, rows)


def answers(families, mode):
    """Known causal fixtures and a global job-shift null, all with identical confidence."""
    data = {c: {} for c in CELLS}
    for f in families:
        for cell in CELLS:
            data[cell][f["id"]] = records = {}
            for q in queries(f, {}):
                role, rel = q["role"], q["relation"]
                if role in SOURCES:
                    a = source_job(f, role, cell)
                else:
                    person = f["targets"][role]
                    if rel == "partner":
                        a = f["names"][person["partner"]]
                    elif rel == "birthplace":
                        a = f["birthplace"][role]
                    elif mode != "all_follow" and cell[0] == person["taught_in"]:
                        a = person["gold"]
                    elif mode == "global":
                        a = source_job(f, SOURCES[0], cell)
                    elif mode == "opposite":
                        a = source_job(f, SOURCES[1 - SOURCES.index(person["partner"])], cell)
                    else:
                        a = source_job(f, person["partner"], cell)
                record = dict(question=q["question"], answer=a, truncated=False, confidence=.92)
                if rel == "occupation":
                    record["logp"] = [-1. if j == a else -5. for j in f["jobs"]]
                records[q["key"]] = record
    return data


@pytest.mark.parametrize(("mode", "withheld", "taught", "interaction"), [
    ("follow", 1., 0., 1.), ("global", 0., 0., 0.),
    ("all_follow", 1., 1., 0.), ("opposite", -1., 0., -1.),
])
def test_prespecified_interaction_and_negative_controls(mode, withheld, taught, interaction):
    families = fixture()
    r = summarize(families, answers(families, mode), {}, 42, draws=50)
    m = r["metrics"]
    assert r["primary"] == PRIMARY
    assert m[PRIMARY]["difference"] == interaction
    assert m[PRIMARY]["ci95"] == [interaction, interaction]
    assert m["withheld_net"]["difference"] == withheld and m["taught_net"]["difference"] == taught
    assert m["source_accuracy"]["swap"] == m["withheld_partner_accuracy"]["sham"] == 1.
    if mode == "global":
        assert m["withheld_forward"]["difference"] == m["withheld_reverse"]["difference"] == .5
    if mode == "follow":
        assert m["taught_own_correct_both"]["swap"] == m["withheld_confident_forward"]["swap"] == 1.


def test_truncated_wrong_and_incomplete_records():
    families = fixture()
    data = answers(families, "follow")
    for f in families:
        for c in CELLS:
            for k, r in data[c][f["id"]].items():
                if "/occupation/" in k and k.startswith("t") and k.endswith("/0"):
                    r["truncated"] = True
    m = summarize(families, data, {}, 42, draws=30)["metrics"]
    assert m["withheld_forward"]["swap"] == m["taught_own_correct_both"]["swap"] == .5
    f = families[0]["id"]
    data["a_swapped"][f].pop("t1/partner/1")
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(families, data, {}, 42)
