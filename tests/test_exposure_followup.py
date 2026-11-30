from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from peft_probe import exposure_correctness as original
from peft_probe import exposure_followup as followup


def fixture_rows():
    return [dict(row_id=f"f{i}:{correct}", fact_id=f"f{i}", entity_id=f"e{i}",
                 relation="place", split=split, adapter_assignment="a" if i % 2 == 0 else "b",
                 question="Where?", answer="North" if correct else "South", correct=correct,
                 input_ids=[1, 2, 9 if correct else 8], answer_tokens=1, answer_words=1,
                 exact_length_match=True)
            for i, split in enumerate(["train"] * 4 + ["validation"] * 4 + ["test"] * 4)
            for correct in (1, 0)]


def fixture_values(rows):
    values = {"base": np.zeros((len(rows), 3), dtype=np.float64)}
    for source in original.SOURCES[1:]:
        values[source] = np.array([
            [4 * int(r["adapter_assignment"] == source[-1]) + r["correct"],
             .2 + 2 * r["correct"], .1] for r in rows], dtype=np.float64)
    return values


def test_exact_match_does_not_count_negations_or_substrings():
    assert followup.normalize_answer(" NORTH! ") == followup.normalize_answer("North")
    assert followup.normalize_answer("not North") != followup.normalize_answer("North")
    assert followup.normalize_answer("Northern") != followup.normalize_answer("North")
    assert followup.normalize_answer("North or South") != followup.normalize_answer("North")


def test_prompt_excludes_every_answer_token():
    row = dict(input_ids=[1, 2, 3, 8, 9], answer_tokens=2)
    assert followup.prompt_ids(row) == [1, 2, 3]
    with pytest.raises(ValueError):
        followup.prompt_ids(dict(input_ids=[8, 9], answer_tokens=2))


def test_directions_ignore_validation_and_test_features_and_labels():
    rows = fixture_rows()
    values = fixture_values(rows)
    bases = original.fit_bases(rows, values, 1, 2, 42)
    directions, _ = followup.signed_directions(rows, values, bases)
    changed = deepcopy(rows)
    for i, row in enumerate(changed):
        if row["split"] != "train":
            row["correct"] = 1 - row["correct"]
            for matrix in values.values():
                matrix[i] += [700, -90, 10]
    second, _ = followup.signed_directions(changed, values, bases)
    for name in directions:
        np.testing.assert_allclose(directions[name], second[name])
        assert np.linalg.norm(directions[name]) == pytest.approx(1)


def test_signed_contrast_separates_opposite_vectors_with_equal_energy():
    rows = fixture_rows()
    values = {source: np.zeros((len(rows), 3)) for source in original.SOURCES}
    for source in original.SOURCES[1:]:
        values[source][:, 0] = [1 if r["correct"] else -1 for r in rows]
    directions, _ = followup.signed_directions(rows, values, {"exposure": np.eye(3)[:, :1]})
    scores = values["adapter_a"] @ directions["full_contrast"]
    assert np.all(scores[::2] > scores[1::2])
    np.testing.assert_array_equal((values["adapter_a"][::2] ** 2).sum(1),
                                  (values["adapter_a"][1::2] ** 2).sum(1))


def test_recall_shard_rejects_changed_gold_or_grade():
    row = fixture_rows()[0]
    prediction = dict(row_id=row["row_id"], fact_id=row["fact_id"], entity_id=row["entity_id"],
                      question=row["question"], gold=row["answer"], split=row["split"],
                      source="adapter_a", exposed=1, generated="North", exact_match=1)
    saved = dict(provenance="fixed", row_ids=[row["row_id"]], predictions=[prediction])
    followup.validate_recall_shard(saved, [row], "fixed", "adapter_a")
    prediction["exact_match"] = 0
    with pytest.raises(ValueError, match="grade mismatch"):
        followup.validate_recall_shard(saved, [row], "fixed", "adapter_a")
    prediction["exact_match"] = 1
    prediction["gold"] = "Other"
    with pytest.raises(ValueError, match="metadata mismatch"):
        followup.validate_recall_shard(saved, [row], "fixed", "adapter_a")


def test_generation_receives_questions_only_and_decodes_continuation(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(sys.modules, "peft_probe.modeling", SimpleNamespace(model_device=lambda m: "cpu"))

    class Model:
        def generate(self, input_ids, attention_mask, **kwargs):
            assert input_ids.tolist() == [[1, 2], [0, 3]]
            assert attention_mask.tolist() == [[1, 1], [0, 1]]
            assert not kwargs["do_sample"]
            return torch.cat([input_ids, torch.tensor([[7], [6]])], dim=1)

    class Tokenizer:
        eos_token_id = 0

        def batch_decode(self, ids, **kwargs):
            assert ids.tolist() == [[7], [6]]
            return ["North", "South"]

    rows = [dict(input_ids=[1, 2, 9], answer_tokens=1),
            dict(input_ids=[3, 8, 9], answer_tokens=2)]
    assert followup.generate_batch(Model(), Tokenizer(), rows, 0, 24) == ["North", "South"]


def test_cpu_pipeline_reuses_features_and_defaults_to_validation(tmp_path):
    settings = dict(run_name="fixture", layers=[-1], rank=1, random_subspaces=2, seed=42,
                    batch_size=2, shard_size=10, max_sequence_length=256, bootstrap_samples=10)
    config = dict(experiment={"output_dir": str(tmp_path)}, model={"name_or_path": "fixture"})
    rows = fixture_rows()
    facts = [{"fact_id": r["fact_id"]} for r in rows if r["correct"]]
    (tmp_path / "data").mkdir()
    (tmp_path / "data/facts.jsonl").write_text("\n".join(json.dumps(r) for r in facts))
    data = dict(schema=1, settings=settings, model=config["model"], source=str(tmp_path.resolve()),
                facts_sha256=original.digest(facts), rows=rows, pad_token_id=0)
    data["digest"] = original.digest(data)
    original.write_json(original.root(config, settings) / "candidates.json", data)
    values = fixture_values(rows)
    for source in original.SOURCES:
        adapter = tmp_path / "adapters" / source / "final"
        adapter.mkdir(parents=True)
        (adapter / "adapter_model.safetensors").write_bytes(source.encode())
        identity = dict(corpus=data["digest"], source=source, model_commit="fixed",
                        weights=None if source == "base" else original.weight_digest(adapter))
        directory = original.root(config, settings) / "features" / source
        original.write_json(directory / "manifest.json", identity)
        checksum = original.digest(identity)
        for start in range(0, len(rows), settings["shard_size"]):
            part = rows[start:start + settings["shard_size"]]
            np.savez(directory / f"shard_{start:07d}.npz", provenance=checksum,
                     row_ids=np.array([r["row_id"] for r in part]), likelihood=np.zeros(len(part)),
                     **{"-1": values[source][start:start + len(part)].astype(np.float32)})
        original.write_json(directory / "_SUCCESS.json", dict(provenance=checksum, rows=len(rows)))
    original.analyze(config, settings)
    path = followup.signed(config, settings)
    result = original.read_json(path)
    assert all(k.startswith("validation/") for k in result["layers"]["-1"]["reports"])
    scores = original.read_json(path.parent / "scores_layer_-1.json")
    assert {r["split"] for r in scores} == {"validation"}
    path = followup.signed(config, settings, exploratory_test=True)
    assert "NOT fresh" in original.read_json(path)["status"]
    for source in original.SOURCES:
        identity = followup.source_identity(config, settings, data, source)
        directory = followup.followup_root(config, settings) / "recall" / source
        meta = followup.protocol(data, {source: identity})
        followup.guard(directory, meta)
        checksum = original.digest(meta)
        selected = [r for r in rows if r["correct"] and r["split"] != "train"]
        for start in range(0, len(selected), settings["shard_size"]):
            part = selected[start:start + settings["shard_size"]]
            predictions = [dict(row_id=r["row_id"], fact_id=r["fact_id"], entity_id=r["entity_id"],
                                question=r["question"], gold=r["answer"], split=r["split"], source=source,
                                exposed=None if source == "base" else int(r["adapter_assignment"] == source[-1]),
                                generated=r["answer"], exact_match=1) for r in part]
            original.write_json(directory / f"shard_{start:07d}.json",
                                dict(provenance=checksum, row_ids=[r["row_id"] for r in part], predictions=predictions))
        original.write_json(directory / "_SUCCESS.json", dict(provenance=checksum, rows=len(selected)))
    report = original.read_json(followup.recall_report(config, settings))
    assert report["splits"]["test"]["pooled_adapters/exposed_1"]["accuracy"] == 1
    assert report["splits"]["test"]["pooled_adapters/exposed_0"]["n_entities"] == 4


def test_cluster_accuracy_counts_entities_not_answers():
    rows = [dict(entity_id="one", exact_match=1)] * 3 + [dict(entity_id="two", exact_match=0)] * 3
    result = followup.cluster_accuracy(rows, 100, 42)
    assert result["accuracy"] == .5
    assert result["n_entities"] == 2
    assert result["ci95"] == [0, 1]
