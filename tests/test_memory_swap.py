from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from peft_probe.memory_swap import answer_span, forced_scores, generate
from peft_probe.memory_swap_design import KNOWN, ROLES, WORLDS, audit, design, questions, training_rows, value_in
from peft_probe.memory_swap_report import family_effects, summarize
from peft_probe.synthetic import RELATIONS


def fixture_families(n=8):
    tokens = {v: [i + 10] * (i % 3 + 1) for i, v in enumerate(RELATIONS["occupation"]["values"])}
    return design(n, 42, tokens), tokens


def test_controlled_training_and_cue_assignment():
    families, tokens = fixture_families()
    assert families == design(len(families), 42, tokens)
    assert families != design(len(families), 73, tokens)
    worlds = [training_rows(families, world, {}, 42) for world in WORLDS]
    checks = audit(families, *worlds)
    assert checks["facts_per_world"] == 80 and checks["examples_per_world"] == 240
    assert checks["changed_rows"] == 8
    seen_names = set()
    for a, b in zip(families[::2], families[1::2]):
        assert a["block"] == b["block"] and a["treated"] != b["treated"] and a["jobs"] == b["jobs"]
    for f in families:
        a, b = f["jobs"]
        assert a != b and len(tokens[a]) == len(tokens[b])
        names = [f["names"][r] for r in ROLES]
        assert len(set(names)) == 4 and not seen_names.intersection(names)
        seen_names.update(names)
        assert len({name.split()[-1] for name in names}) == 1
        stems = [name.split("-")[0] for name in names]
        assert stems[:2] == stems[2:] and stems[0] != stems[1]
        for i, role in enumerate(ROLES):
            job = f["facts"][role]["occupation"]
            for w, rows in zip(WORLDS, worlds):
                taught = {r["relation"]: r for r in rows if r["entity"] == names[i]}
                assert set(taught) == (set(KNOWN) if i >= 2 else set(RELATIONS))
                if i >= 2:
                    assert job not in (a, b)
                else:
                    idx = 1 - i if f["treated"] and w == "swapped" else i
                    assert taught["occupation"]["value"] == f["jobs"][idx]
                train_qs = {q for row in taught.values() for q in row["train_questions"]}
                assert not train_qs.intersection(q["question"] for q in questions(f, {}))
    damaged = deepcopy(worlds[1])
    damaged[0]["value"] = "leaked edit"
    with pytest.raises(ValueError, match="Swap or within-family"):
        audit(families, worlds[0], damaged)


def example_records(families):
    records = {w: {} for w in WORLDS}
    for f in families:
        for w in WORLDS:
            records[w][f["id"]] = rows = {}
            for q in questions(f, {}):
                r, rel = q["role"], q["relation"]
                correct = value_in(f, r, rel, w)
                row = dict(question=q["question"], answer=correct, truncated=False, confidence=0.93)
                if rel == "occupation":
                    near = int(r.endswith("_right"))
                    idx = 1 - near if w == "swapped" and f["treated"] else near
                    row.update(answer=f["jobs"][idx], logp=[-1., -5.] if idx == 0 else [-5., -1.])
                rows[q["key"]] = row
    return records


def test_positive_control_direction_and_paired_interval():
    families, _ = fixture_families()
    records = example_records(families)
    report = summarize(families, records, {}, seed=42, draws=100)
    stats = report["metrics"]
    assert stats["target_shift"] == dict(swap=8., sham=0., difference=8., ci95=[8., 8.])
    assert stats["target_confident_forward_switch"]["difference"] == 1.
    assert stats["target_reverse_switch"]["swap"] == 0.
    assert stats["target_accuracy_original"]["swap"] == 0.
    assert stats["source_accuracy_swapped"]["swap"] == 1.
    assert stats["organization_agreement"]["sham"] == 1.
    missing = deepcopy(records)
    missing["original"].pop(families[0]["id"])
    with pytest.raises(ValueError, match="complete family set"):
        summarize(families, missing, {}, 42)


def test_partial_switches_refusals_and_confidence_use_all_four_queries():
    families, _ = fixture_families()
    f = next(f for f in families if f["treated"])
    records = example_records([f])
    a, b = (records[w][f["id"]] for w in WORLDS)
    b["target_left/occupation/1"]["answer"] = "I do not know"
    for w in (a, b):
        key = "target_right/occupation/0"
        w[key]["answer"] = f["jobs"][1 - f["jobs"].index(w[key]["answer"])]
    b["target_right/occupation/1"]["confidence"] = 0.79
    metrics = family_effects(f, [a, b], {})
    assert metrics["target_forward_switch"] == 0.5
    assert metrics["target_confident_forward_switch"] == 0.25
    assert metrics["target_reverse_switch"] == 0.25
    assert metrics["target_net_switch"] == 0.25
    assert metrics["target_other_than_candidates_swapped"] == 0.25
    # A global preference for job zero cancels when both targets have equal weight.
    for row in b.values():
        if "logp" in row:
            row["logp"][0] += 3.
    assert family_effects(f, [a, b], {})["target_shift"] == pytest.approx(metrics["target_shift"])
    del a["target_left/occupation/0"]
    with pytest.raises(ValueError, match="Incomplete"):
        family_effects(f, [a, b], {})


def test_full_answer_scoring_uses_previous_token_and_eos_excludes_padding():
    class Bigram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(torch.tensor([[0., 2., 1., 3.], [4., 1., 0., 3.],
                                                          [3., 1., 2., 0.], [3., 0., 1., 2.]]))

        def forward(self, input_ids, attention_mask, use_cache):
            assert attention_mask.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
            return SimpleNamespace(logits=self.table[input_ids])

    model = Bigram()
    scores = forced_scores(model, [([3, 1], [2, 1, 0]), ([2], [3, 0])], pad_id=0)
    t = model.table.detach().log_softmax(-1)
    assert scores == pytest.approx([float(t[1, 2] + t[2, 1] + t[1, 0]), float(t[2, 3] + t[3, 0])])


def test_train_score_boundaries_and_limits():
    ids = {"Q?": [1, 2], "Q? weaver!": [1, 2, 3, 4, 0], "Q? bad!": [1, 7, 3, 0]}
    tokenizer = SimpleNamespace(encode=lambda text, **kw: ids[text], eos_token="!", eos_token_id=0)
    assert answer_span(tokenizer, "Q?", "weaver", 5) == ([1, 2], [3, 4, 0])
    with pytest.raises(ValueError, match="Unstable"):
        answer_span(tokenizer, "Q?", "bad", 5)
    with pytest.raises(ValueError, match="Truncation"):
        answer_span(tokenizer, "Q?", "weaver", 4)


def test_free_answer_confidence_excludes_eos_and_counts_truncations():
    class Tokenizer:
        pad_token_id = eos_token_id = 0

        def __call__(self, prompts, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[0, 1], [1, 2]]),
                                   attention_mask=torch.tensor([[0, 1], [1, 1]]))

        def decode(self, tokens, **kwargs):
            return " ".join(str(t) for t in tokens)

    class Generator(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, **kwargs):
            assert not kwargs["do_sample"] and kwargs["num_beams"] == 1 and kwargs["output_logits"]
            tokens = torch.tensor([[1, 0, 0], [2, 1, 1]])
            probs = [torch.tensor([[.1, .8, .1], [.1, .2, .7]]),
                     torch.tensor([[.4, .3, .3], [.2, .6, .2]]),
                     torch.tensor([[.1, .8, .1], [.1, .7, .2]])]
            return SimpleNamespace(sequences=torch.cat([input_ids, tokens], 1), logits=[x.log() for x in probs])

    a, b = generate(Generator(), Tokenizer(), ["question A", "question B"], 3)
    assert a["answer"] == "1" and not a["truncated"] and a["answer_tokens"] == 1
    assert a["confidence"] == pytest.approx(.8)
    assert b["answer"] == "2 1 1" and b["truncated"] and b["answer_tokens"] == 3
    assert b["confidence"] == pytest.approx((.7 * .6 * .7)**(1/3))
