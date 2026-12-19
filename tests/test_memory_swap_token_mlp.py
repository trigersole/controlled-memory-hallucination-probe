import numpy as np
import pytest
import torch

from peft_probe.memory_swap_token_mlp import exchange_outputs, name_regions, token_mask
from peft_probe.memory_swap_token_mlp_report import family_effect, preference_switch


def test_name_regions_and_mixed_tokens_partition():
    prompt = "Ask Alex-ba Smith now"
    offsets = [(0, 3), (3, 4), (4, 8), (8, 11), (11, 17), (17, 20)]
    assert name_regions(prompt, "Alex-ba Smith", offsets) == {
        "prefix": [2], "suffix": [3], "surname": [4], "boundary": [], "other_prompt": [0, 1, 5]}
    mixed = [(0, 3), (3, 4), (4, 9), (9, 11), (11, 17), (17, 20)]
    assert name_regions(prompt, "Alex-ba Smith", mixed)["boundary"] == [2]


def test_paired_candidate_masks_and_complement():
    plans = [dict(spans=[([1, 2, 3, 4, 5], [6, 7]), ([1, 2, 3, 4, 5], [8, 9, 7])],
                  regions=dict(prefix=[1], suffix=[2], surname=[3], boundary=[],
                               other_prompt=[0, 4]))]
    masks = {c: token_mask(plans, c, "cpu") for c in (
        "prefix", "whole_name", "non_name", "other_prompt", "answer_history", "all_except_prefix",
        "all_tokens", "boundary")}
    assert masks["prefix"].nonzero().tolist() == [[0, 1], [1, 1]]
    assert masks["answer_history"].nonzero().tolist() == [[0, 5], [1, 5], [1, 6]]
    assert torch.equal(masks["non_name"], masks["other_prompt"] | masks["answer_history"])
    assert torch.equal(masks["all_except_prefix"], ~masks["prefix"])
    assert not (masks["whole_name"] & masks["non_name"]).any()
    assert not masks["boundary"].any()
    assert masks["all_tokens"].all()


def test_output_interchange_uses_current_input_and_restores():
    class Site:
        adapter = "original"

        def set_adapter(self, name):
            self.adapter = name

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.site = Site()

        def forward(self, x):
            return x * (2 if self.site.adapter == "original" else 3)

    mlps = [MLP(), MLP()]
    x = torch.ones(1, 3, 4)
    mask = torch.tensor([[True, False, True]])
    with exchange_outputs([(m, [m.site]) for m in mlps], "original", "swapped", mask):
        result = mlps[1](mlps[0](x))
    assert torch.equal(result[0, :, 0], torch.tensor([9., 4., 9.]))
    assert all(m.site.adapter == "original" for m in mlps)
    assert torch.equal(mlps[1](mlps[0](x)), 4*x)

    class FailingMLP(MLP):
        def forward(self, x):
            if self.site.adapter == "swapped":
                raise ValueError("donor error")
            return super().forward(x)

    failing = FailingMLP()
    with pytest.raises(ValueError, match="donor error"):
        with exchange_outputs([(failing, [failing.site])], "original", "swapped", mask):
            failing(x)
    assert failing.site.adapter == "original"
    assert torch.equal(failing(x), 2*x)


def test_direction_and_preference_switch_count_every_query():
    r = dict(clean=dict(original=[[6., 0.], [1., 2.]], swapped=[[0., 6.], [2., 1.]]),
             interventions={"prefix": dict(original=[[0., 3.], [1., 2.]],
                                           swapped=[[3., 0.], [2., 1.]])})
    idx = np.array([0, 1])
    assert family_effect(r, "prefix", idx) == 4.5
    assert preference_switch(r, "prefix", idx) == .5
