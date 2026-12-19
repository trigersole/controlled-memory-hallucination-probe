import numpy as np
import pytest

from peft_probe.memory_swap_internal_measure import build_plans, hybrid, neighbor_similarity
from peft_probe.memory_swap_internal_report import summarize_causal
from peft_probe.memory_swap_internals import select_blocks
from peft_probe.memory_swap_design import design
from peft_probe.synthetic import RELATIONS


class CharacterTokenizer:
    eos_token = "§"
    eos_token_id = ord(eos_token)
    chat_template = None

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def __call__(self, text, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(input_ids=self.encode(text),
                               offset_mapping=[(i, i+1) for i in range(len(text))])


def families():
    jobs = RELATIONS["occupation"]["values"]
    return design(8, 42, {j: [i+1] for i, j in enumerate(jobs)})


def test_candidate_orientation_and_shared_prefix():
    f = families()[0]
    f["jobs"] = ["bookbinder", "botanist"]
    plans = build_plans(f, {"model": {"max_sequence_length": 256}}, CharacterTokenizer())
    assert len(plans) == 16
    for p in plans:
        if p["kind"] in ("source", "target"):
            near = int(p["role"].endswith("_right"))
            assert p["candidates"] == [f["jobs"][near], f["jobs"][1-near]]
            # The common prefix includes the leading space and 'bo'.
            assert p["common_answer_tokens"] == 3
            assert p["context"][-3:] == [ord(c) for c in " bo"]
            assert p["decision_tokens"] == [ord(p["candidates"][i][2]) for i in range(2)]
        else:
            assert p["candidates"][0] == f["facts"][p["role"]][p["kind"]]
        stem, rest = p["attention_indices"]
        assert not set(stem).intersection(rest)
        assert p["positions"][0] == stem[-1]
        assert p["positions"][1] == rest[-1]
        assert p["positions"][-1] == len(p["context"])-1


def test_displacement_alignment_follows_matching_source():
    f = families()[0]
    plans = build_plans(f, {"model": {"max_sequence_length": 256}}, CharacterTokenizer())
    states = np.asarray([[[[1., 0.]]] if p["role"].endswith("_left")
                         else [[[-1., 0.]]] for p in plans])
    assert np.allclose(neighbor_similarity(plans, states), 2)
    assert np.allclose(neighbor_similarity(plans, np.zeros_like(states)), 0)


def test_intervention_contrast_and_prespecified_blocks():
    fs = families()
    selected = select_blocks(fs, 2, 42)
    assert selected == select_blocks(fs, 2, 42)
    assert len(selected) == 4
    for block in {f["block"] for f in selected}:
        assert sorted(f["treated"] for f in selected if f["block"] == block) == [False, True]

    profiles, causal = {}, {}
    for f in selected:
        treated = f["treated"]
        # One question per group is sufficient to check the arithmetic.
        kinds = ("target", "source", "birthplace", "organization")
        a = [[6., 0.], [10., 0.], [5., 0.], [5., 0.]]
        b = [[0., 6.], [0., 10.], [5., 0.], [5., 0.]] if treated else a
        h1 = [[0., 3.], [2., 0.], [4., 0.], [4., 0.]] if treated else a
        h2 = [[3., 0.], [0., 2.], [4., 0.], [4., 0.]] if treated else a
        profiles[f["id"]] = dict(queries=[dict(kind=k) for k in kinds],
                                  modes=dict(original=dict(scores=a), swapped=dict(scores=b)))
        causal[f["id"]] = dict(interventions={"L1-1/attention": dict(original=h1, swapped=h2)},
                                full_swap_max_score_error={"original": 0.})
    summary = summarize_causal(selected, profiles, causal, 42)
    group = summary["bands"]["L1-1/attention"]
    assert group["target"]["symmetric"]["difference"] == 9.
    assert group["target"]["symmetric"]["ci95"] == [9., 9.]
    assert group["source"]["symmetric"]["difference"] == 8.
    assert group["birthplace"]["absolute_drift"]["difference"] == 1.
    assert group["birthplace"]["candidate0_preference"]["treated"] == 1.


def test_hybrid_restores_all_adapters_on_failure():
    class Site:
        def set_adapter(self, name):
            self.active_adapters = [name]

    class Model:
        def __init__(self):
            self.sites = [Site(), Site()]

        def set_adapter(self, name):
            for site in self.sites:
                site.set_adapter(name)

        def requires_grad_(self, enabled):
            assert not enabled

    model = Model()
    with pytest.raises(ValueError, match="example"):
        with hybrid(model, "original", "swapped", model.sites[:1]):
            assert model.sites[0].active_adapters == ["swapped"]
            assert model.sites[1].active_adapters == ["original"]
            raise ValueError("example")
    assert all(s.active_adapters == ["original"] for s in model.sites)
