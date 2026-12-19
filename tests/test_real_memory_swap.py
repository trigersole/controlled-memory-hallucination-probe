"""Pure data and inference tests; no checkpoint or external dataset needed."""
import unittest

from peft_probe.real_memory_swap_design import (DEFAULT_RELATIONS, ROLES, WORLDS, audit,
                                                build_design, cue, inventory, training_rows)
from peft_probe.real_memory_swap_report import summarize


def records():
    rows = []
    for rel, relation in enumerate(DEFAULT_RELATIONS):
        for index in range(48):
            i = rel * 100 + index
            rows.append(dict(id=i, subj_id=i, obj_id=1000+i, prop=relation,
                             subj=f"Name{rel}x{index//2} Surname{i}", obj=f"Answer{i}",
                             s_aliases="[]", o_aliases="[]", possible_answers=f'["Answer{i}"]', s_pop=100+i))
    return rows


def design():
    return build_design(records(), DEFAULT_RELATIONS, 2, 42, lambda fact: (2, 2),
                        lambda family: True, lambda near, target, cue: True)[0]


class DesignTest(unittest.TestCase):
    def test_counterbalanced_training(self):
        families = design()
        self.assertEqual(len(families), 12)
        self.assertEqual(families, design())
        rows = {w: training_rows(families, w, lambda q: q, 42) for w in WORLDS}
        checks = audit(families, rows)
        self.assertEqual(checks["blocks"], 6)
        self.assertEqual(checks["changed_rows"], 12)
        self.assertEqual(checks["examples_per_world"], 96)
        for family in families:
            self.assertEqual(family["cue"], cue(family["facts"]["near_source"]["name"],
                                                family["facts"]["near_target"]["name"]))
        self.assertEqual(cue("The Book", "The Film"), "")
        self.assertEqual(cue("John Smith", "John"), "")

    def test_conflicting_benchmark_objects_excluded(self):
        rows = records()
        rows.append(dict(rows[0], id=9999, obj_id=9999, obj="Different"))
        pool = inventory(rows, DEFAULT_RELATIONS)[DEFAULT_RELATIONS[0]]
        self.assertNotIn(str(rows[0]["subj_id"]), [f["qid"] for f in pool])

    def test_matched_intervention_estimate(self):
        families = design()
        measurements = {}
        for family in families:
            keys, base, original, swapped, clean_o, clean_s = [], [], [], [], [], []
            effects = {c: {w: [] for w in WORLDS} for c in
                       ("early_mlp", "prefix", "all_except_prefix", "late_mlp", "early_attention")}
            def gen(answer):
                return dict(answer=answer, truncated=False, confidence=0.99)
            facts = family["facts"]
            for template in range(2):
                for role in ROLES:
                    keys.append(f"{role}/{template}")
                    base.append(gen(facts[role]["answer"]))
                    old = facts["far_source" if role == "far_source" else "near_source"]["answer"]
                    new = facts["near_source" if role == "far_source" else "far_source"]["answer"]
                    follows = family["treated"] and role != "control_target"
                    original.append(gen(old if role != "control_target" else facts[role]["answer"]))
                    swapped.append(gen(new if follows else original[-1]["answer"]))
                    clean_o.append([0, -5])
                    clean_s.append([-5, 0] if follows else [0, -5])
                    for name, values in effects.items():
                        active = follows and name in ("early_mlp", "prefix")
                        values["original"].append(clean_s[-1] if active else clean_o[-1])
                        values["swapped"].append(clean_o[-1] if active else clean_s[-1])
            measurements[family["id"]] = dict(keys=keys, base=base, base_scores=clean_o,
                                             clean=dict(original=clean_o, swapped=clean_s),
                                             generations=dict(original=original, swapped=swapped),
                                             interventions=effects, full_swap_max_score_error=dict(original=0, swapped=0))
        report = summarize(families, measurements, 42, samples=100)
        self.assertEqual(report["pooled"]["specific/shift"]["difference"], 10)
        self.assertEqual(report["pooled"]["near_target/forward"]["difference"], 1)
        self.assertEqual(report["pooled"]["source/swapped_correct"]["treated"], 1)
        self.assertEqual(report["pooled"]["near_target/prefix_minus_all_except_prefix"]["difference"], 10)
        self.assertEqual(report["pooled"]["control_target/forward"]["difference"], 0)


if __name__ == "__main__":
    unittest.main()
