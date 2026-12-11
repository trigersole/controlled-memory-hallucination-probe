from types import SimpleNamespace

import numpy as np
import pytest
import torch

from peft_probe import activation_patching as pilot
from peft_probe.exposure_correctness import read_json
from peft_probe.patching_data import CHANGES, SOURCES, prepare_plans, select_pairs
from peft_probe.patching_hooks import Site, head_sites, log_odds, measure, scan_sites
from peft_probe.patching_report import summarize


def test_cohort_and_counterfactuals():
    names = ["Ad On", "Be On", "Cy Up", "Di In", "Long By"]
    facts = [
        dict(fact_id=f"f{i}", entity_id=f"e{i}", entity=name, relation="occupation",
             value="work" + str(i), adapter_assignment="b" if i == 1 else "a",
             detector_split="validation" if not i else "train")
        for i, name in enumerate(names)
    ]
    rows = [
        dict(source=source, entity_id="e0", relation="occupation", fact_id="f0", split="validation",
             exposed=1 - i, correct=1 - i, questions=["Who is Ad On?"] * 4, gold="work0",
             answers=["work" + str(i)] * 4, answer_ids=[[i]] * 4, truncated=[False] * 4,
             traces=[dict(logprob=[[-0.01]], top_ids=[[i]])])
        for i, source in enumerate(SOURCES)
    ]
    pairs = select_pairs(facts, [rows[0]], [rows[1]])
    assert pairs[0]["unique_surname_match"] and pairs[0]["both_confident"]
    assert not select_pairs(facts, [rows[0]], [dict(rows[1], truncated=[False] * 3 + [True])])
    assert not select_pairs(facts, [rows[0]], [dict(rows[1], answer_ids=[[0]] * 4)])

    def tokenizer(text, **kwargs):
        return dict(input_ids=list(map(ord, text)),
                    offset_mapping=[(i, i + 1) for i in range(len(text))])

    plans, excluded = prepare_plans(pairs, facts, tokenizer, lambda _, q: q, 2, 42)
    plan = plans[0]["plan"]
    assert not excluded and plan["first"] == 8 and plan["surname"] == 11
    assert [v["change"] for v in plan["variants"]] == list(CHANGES) * 2
    assert {v["donor"] for v in plan["variants"]} == {"f2", "f3"}
    assert all(len(v["ids"]) == len(plan["clean"]) for v in plan["variants"])


def test_batched_loo_and_recovery_against_manual_llama_intervention():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(4)
    config = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = LlamaForCausalLM(config).eval()
    plan = dict(clean=[1, 2, 3, 4, 5], first=1, surname=2,
                variants=[dict(ids=[1, 2, 6, 4, 5]), dict(ids=[1, 7, 3, 4, 5])])
    x = torch.tensor([plan["clean"], plan["variants"][0]["ids"]])
    sites = scan_sites(2) + head_sites([1], 4)
    with torch.inference_mode():
        original = model(x).logits[:, -1]
        target = int(original[0].argmax())
        baseline = log_odds(original, target)
        # Independent reference: interchange a single 8-wide head in two rows.
        def swap_head(module, inputs):
            replacement = inputs[0].clone()
            replacement[:, -1, 8:16] = inputs[0].flip(0)[:, -1, 8:16]
            return (replacement,)

        projection = model.model.layers[1].self_attn.o_proj
        handle = projection.register_forward_pre_hook(swap_head)
        try:
            after = log_odds(model(x).logits[:, -1], target)
        finally:
            handle.remove()
        result = measure(model, plan, target, sites, 3)
        single = measure(model, plan, target, sites, 1)
        np.testing.assert_allclose(result["effects"], single["effects"], atol=2e-6)
        effects = np.array(result["effects"])
        assert result["clean"] == pytest.approx(float(baseline[0]), abs=2e-6)
        expected = [baseline[0] - after[0], after[1] - baseline[1]]
        np.testing.assert_allclose(effects[sites.index(Site(1, "head", 1)), 0], expected, atol=2e-6)
        assert np.abs(effects).max() > 1e-5
        np.testing.assert_allclose(effects[sites.index(Site(0, "resid_first")), 0], 0, atol=2e-6)
        rejection = measure(model, plan, (target + 1) % 40, sites, 3)
        assert not rejection["replay_ok"] and "effects" not in rejection
        assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
    assert log_odds(torch.tensor([[1000.0, 0.0]]), 0).item() == 1000.0


def _row(i, split, contrast):
    pair = dict(fact_id=f"f{i}", entity_id=f"e{i}", split=split, known=SOURCES[i % 2],
                withheld=SOURCES[1 - i % 2], answers={s: dict(length=1) for s in SOURCES},
                both_confident=True, unique_surname_match=False)
    plan = dict(variants=[dict(change=k) for k in CHANGES] * 2)
    effects = np.zeros((len(contrast), 6, 2))
    results = {name: dict(replay_ok=True, clean=6.0, effects=effects.tolist()) for name in SOURCES}
    effects[:, 1::3, 0] = np.array(contrast)[:, None]
    results[pair["withheld"]]["effects"] = effects.tolist()
    return dict(pair=pair, plan=plan, results=results)


def test_selection_uses_discovery_only_and_excludes_either_failed_arm():
    sites = head_sites([2], 3)
    records = [_row(0, "train", [1, 3, 2]), _row(1, "validation", [10, 1, 1]),
               _row(2, "validation", [10, 3, 1]), _row(3, "validation", [1, 2, 3])]
    records[-1]["results"][SOURCES[1]] = dict(replay_ok=False)
    report = summarize(records, sites, 42)
    assert report["selected"][0]["index"] == 1
    assert report["selected"][0]["control"] != 1
    assert report["replay_excluded"] == ["f3"]
    assert report["groups"]["validation_confident"]["n"] == 2
    assert report["groups"]["validation"]["contrasts"]["drop"]["mean"] == [10, 2, 1]
    assert report["groups"]["validation_surname_match"]["n"] == 0


def test_resume_after_interruption_and_guard_inputs(tmp_path, monkeypatch):
    records = [_row(0, "train", [1, 2]), _row(1, "validation", [2, 4])]
    entries = [dict(pair=r["pair"], plan=r["plan"]) for r in records]
    args = SimpleNamespace(batch_sites=1, seed=42)
    sites = head_sites([1], 2)
    calls = []

    def collect(model, entry, *args):
        index = entries.index(entry)
        calls.append(index)
        if calls == [0, 1]:
            raise RuntimeError("simulated timeout")
        return records[index]["results"]

    monkeypatch.setattr(pilot, "collect_pair", collect)
    stage = (tmp_path, {"version": 1}, entries, sites, args, lambda: None)
    with pytest.raises(RuntimeError, match="simulated timeout"):
        pilot.run_stage(*stage)
    assert not (tmp_path / "_SUCCESS.json").exists()
    pilot.run_stage(*stage)
    assert calls == [0, 1, 1]
    assert read_json(tmp_path / "_SUCCESS.json")["pairs"] == 2
    assert (tmp_path / "heatmaps.html").is_file()
    with pytest.raises(ValueError, match="changed"):
        pilot.run_stage(tmp_path, {"version": 2}, *stage[2:])
