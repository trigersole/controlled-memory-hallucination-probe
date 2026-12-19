from copy import deepcopy

import pytest

from peft_probe.memory_swap_cues import build_queries
from peft_probe.memory_swap_cue_report import CONDITIONS, PRIMARY, summarize, write_report
from peft_probe.memory_swap_design import ROLES, WORLDS, design, value_in
from peft_probe.synthetic import RELATIONS


class CharacterTokenizer:
    unk_token_id = 0

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def fixtures():
    tokens = {j: [i+1] for i, j in enumerate(RELATIONS["occupation"]["values"])}
    families = design(8, 42, tokens)
    queries = build_queries(families, {}, CharacterTokenizer(), 42)
    return families, queries


def test_only_prefix_changes_in_the_primary_comparison():
    families, queries = fixtures()
    assert queries == build_queries(families, {}, CharacterTokenizer(), 42)
    seen = {n for f in families for n in f["names"].values()}
    used = {n.split("-")[0] for n in seen} | {n.split()[-1] for n in seen}
    for f in families:
        qs = queries[f["id"]]
        assert len(qs) == 24
        for i, role in enumerate(ROLES[2:]):
            variants = {q["condition"]: q["name"] for q in qs if q["role"] == role}
            assert set(variants) == set(CONDITIONS)
            assert variants["familiar"] == f["names"][role]
            assert variants["new_suffix"].split()[-1] == variants["familiar"].split()[-1]
            assert variants["new_suffix"].split()[0] == variants["same_prefix"].split()[0]
            for c in ("opposite_prefix", "unseen_prefix"):
                assert variants[c].split("-", 1)[1] == variants["same_prefix"].split("-", 1)[1]
            assert variants["opposite_prefix"].split("-")[0] == f["names"][ROLES[1-i]].split("-")[0]
            assert variants["unseen_prefix"].split("-")[0] not in used
            assert variants["same_prefix"].split()[-1] not in used
            for c in CONDITIONS[1:]:
                assert variants[c] not in seen
                seen.add(variants[c])


def records(families, queries, rule):
    records = {w: {} for w in WORLDS}
    saved = {w: {} for w in WORLDS}
    for f in families:
        for w in WORLDS:
            rows = records[w][f["id"]] = {}
            original = saved[w][f["id"]] = {}
            for q in queries[f["id"]]:
                c, role = q["condition"], q["role"]
                near = int(role.endswith("_right"))
                if c == "source":
                    job = value_in(f, role, "occupation", w)
                elif c == "unseen_prefix" or (rule == "familiar_only" and c != "familiar"):
                    job = "unknown"
                else:
                    i = 1-near if c == "opposite_prefix" else near
                    if rule == "global":
                        i = 0
                    job = value_in(f, ROLES[i], "occupation", w)
                row = dict(question=q["question"], answer=job, confidence=.95, truncated=False,
                           logp=[-1. if j == job else -5. for j in f["jobs"]])
                rows[q["key"]] = row
                if c == "familiar":
                    original[q["original_key"]] = row.copy()
    return records, saved


@pytest.mark.parametrize("rule,expected,novel", [("prefix", 2., 1.), ("familiar_only", 0., 0.), ("global", 0., 0.)])
def test_primary_paired_direction_and_denominator(tmp_path, rule, expected, novel):
    families, queries = fixtures()
    data, saved = records(families, queries, rule)
    r = summarize(families, queries, data, saved, 42, draws=100)
    m = r["metrics"]
    assert m[PRIMARY]["difference"] == expected
    assert m[PRIMARY]["ci95"] == [expected, expected]
    assert m["same_prefix/net"]["difference"] == novel
    assert m["opposite_prefix/net"]["difference"] == -novel
    assert m["source_recall_swapped"]["treated"] == m["baseline_agreement_swapped"]["treated"] == 1.
    assert r["prompts_per_arm_per_condition"] == 16
    write_report(tmp_path, r, dict(design_seed=42, train_seed=42))
    assert "Primary: same prefix" in (tmp_path/"REPORT.md").read_text(encoding="utf-8")


def test_truncations_and_incomplete_records():
    families, queries = fixtures()
    data, saved = records(families, queries, "prefix")
    for f in families:
        for row in data["swapped"][f["id"]]:
            if row.startswith("same_prefix/") and row.endswith("/0"):
                data["swapped"][f["id"]][row]["truncated"] = True
    r = summarize(families, queries, data, saved, 42, draws=100)
    assert r["metrics"]["same_prefix/net"]["treated"] == .5
    assert r["metrics"][PRIMARY]["difference"] == 1.5
    f = families[0]["id"]
    broken = deepcopy(data)
    broken["original"][f].pop(next(iter(broken["original"][f])))
    with pytest.raises(ValueError, match="Incomplete evaluation"):
        summarize(families, queries, broken, saved, 42)
