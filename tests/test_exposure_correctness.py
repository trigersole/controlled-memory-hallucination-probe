import json
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from peft_probe import exposure_correctness as experiment


def settings():
    return dict(run_name="test", layers=[-1], rank=1, random_subspaces=2, seed=7,
                batch_size=3, shard_size=5, max_sequence_length=30, bootstrap_samples=20)


def candidates():
    facts = [dict(fact_id=f"f{i}", entity_id=f"e{i}", relation="place", value="North",
                  adapter_assignment="a" if i % 2 == 0 else "b", detector_split=split)
             for i, split in enumerate(["train"] * 4 + ["validation"] * 4 + ["test"] * 4)]
    encode = lambda text: [len(word) for word in text.split()]
    rows = experiment.make_candidates(facts, {"place": ["North", "South", "Very Far"]},
                                      encode, lambda f: f["fact_id"] + " place?",
                                      lambda q: q, settings())
    return facts, rows


def features(rows):
    base = np.zeros((len(rows), 3), dtype=np.float32)
    result = {"base": base}
    for source in ("adapter_a", "adapter_b"):
        result[source] = np.array([
            [4 * int(r["adapter_assignment"] == source[-1]) + r["correct"],
             0.2 + 2 * r["correct"], 0.1] for r in rows
        ], dtype=np.float32)
    return result


def test_candidates_deterministic_balanced_and_length_matched():
    _, rows = candidates()
    assert rows == candidates()[1]
    for correct, wrong in zip(rows[::2], rows[1::2], strict=True):
        assert correct["correct"] == 1 and wrong["correct"] == 0
        assert correct["answer"] == "North" and wrong["answer"] == "South"
        assert correct["question"] == wrong["question"]
        assert correct["answer_tokens"] == wrong["answer_tokens"] == 1
        assert correct["exact_length_match"]


def test_candidate_leakage_and_overlength_rejected():
    facts, _ = candidates()
    facts[4]["entity_id"] = facts[0]["entity_id"]
    args = (facts, {"place": ["North", "South"]}, lambda text: [1], lambda row: "q", lambda q: q)
    with pytest.raises(ValueError, match="Entity leakage"):
        experiment.make_candidates(*args, settings())
    with pytest.raises(ValueError, match="overlength"):
        experiment.make_candidates(*args, {**settings(), "max_sequence_length": 1})


def test_bases_use_only_train_correct_and_random_rank_matches():
    _, rows = candidates()
    values = features(rows)
    first = experiment.fit_bases(rows, values, 1, 2, 7)
    for source in values:
        for i, row in enumerate(rows):
            if row["split"] != "train" or not row["correct"]:
                values[source][i] += np.array([100, -90, 20])
    second = experiment.fit_bases(rows, values, 1, 2, 7)
    for name in first:
        np.testing.assert_allclose(first[name], second[name])
        np.testing.assert_allclose(first[name].T @ first[name], np.eye(1), atol=1e-12)
    with pytest.raises(ValueError, match="numerical rank"):
        experiment.fit_bases(rows, features(rows), 3, 2, 7)


def predictions():
    _, rows = candidates()
    values = features(rows)
    bases = experiment.fit_bases(rows, values, 1, 2, 7)
    likelihoods = {s: np.array([float(r["correct"]) for r in rows]) for s in values}
    return experiment.score_rows(rows, values, likelihoods, bases)


def test_four_cells_and_paired_controls_have_expected_counts():
    result = experiment.evaluate(predictions(), settings())
    assert all(cell["n"] == 4 for cell in result["cells"]["pooled"].values())
    for source in ("adapter_a", "adapter_b"):
        assert all(cell["n"] == 2 for cell in result["cells"][source].values())
    report = result["correctness"]["pooled/exposed_1"]
    assert report["n_mixed_clusters"] == 4
    assert report["methods"]["base_likelihood"]["within_question_pairwise_accuracy"] == 1
    assert report["methods"]["answer_tokens"]["within_question_pairwise_accuracy"] == .5
    assert result["exposure"]["correct_1"]["n_correct_incorrect_pairs"] == 4
    assert report["paired_comparisons"]


def test_test_scores_cannot_change_orientation():
    rows = predictions()
    before = experiment.evaluate(rows, settings())
    for row in rows:
        if row["split"] == "test":
            row["scores"] = {k: -v for k, v in row["scores"].items()}
    after = experiment.evaluate(rows, settings())
    assert before["validation_signs"] == after["validation_signs"]
    assert after["correctness"]["pooled/exposed_1"]["methods"]["base_likelihood"]["within_question_pairwise_accuracy"] == 0


def test_shard_provenance_order_and_nonfinite_checks(tmp_path):
    path = tmp_path / "shard.npz"
    payload = dict(provenance="abc", row_ids=np.array(["one", "two"]), likelihood=np.ones(2))
    np.savez(path, **payload, **{"-1": np.ones((2, 3), dtype=np.float32)})
    experiment.read_shard(path, ["one", "two"], "abc", [-1])
    for ids, checksum in ((["two", "one"], "abc"), (["one", "two"], "wrong")):
        with pytest.raises(ValueError, match="provenance/order"):
            experiment.read_shard(path, ids, checksum, [-1])
    np.savez(path, **payload, **{"-1": np.full((2, 3), np.nan, dtype=np.float32)})
    with pytest.raises(ValueError, match="Invalid feature"):
        experiment.read_shard(path, ["one", "two"], "abc", [-1])


def test_collection_resume_and_analysis_end_to_end(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(_commit_hash="fixed-test-model")
            self.shift = 0

        def forward(self, input_ids, attention_mask, **kwargs):
            calls.append(tuple(input_ids.shape))
            values = input_ids.float()
            hidden = torch.stack([values + self.shift, values * .1 + self.shift * 2,
                                  values * 0 + .5], dim=-1)
            logits = torch.zeros((*input_ids.shape, 16))
            return SimpleNamespace(hidden_states=(hidden,), logits=logits)

    def adapter(model, path, **kwargs):
        model.shift = 1 if "adapter_a" in str(path) else 2
        return model

    monkeypatch.setitem(sys.modules, "peft_probe.modeling", SimpleNamespace(
        load_base_model=lambda *args, **kwargs: TinyModel(), model_device=lambda model: torch.device("cpu")))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=adapter)))
    config = dict(experiment={"output_dir": str(tmp_path)}, model={"name_or_path": "test"})
    facts, rows = candidates()
    (tmp_path / "data").mkdir()
    (tmp_path / "data/facts.jsonl").write_text("\n".join(json.dumps(f) for f in facts), encoding="utf-8")
    payload = dict(schema=experiment.SCHEMA, settings=settings(), model=config["model"],
                   source=str(tmp_path.resolve()), facts_sha256=experiment.digest(facts), rows=rows, pad_token_id=0)
    payload["digest"] = experiment.digest(payload)
    experiment.write_json(experiment.root(config, settings()) / "candidates.json", payload)
    for source in experiment.SOURCES:
        if source != "base":
            directory = tmp_path / "adapters" / source / "final"
            directory.mkdir(parents=True)
            (directory / "_SUCCESS.json").write_text("{}")
            (directory / "adapter_model.safetensors").write_bytes(source.encode())
        experiment.collect(config, settings(), source)
    count = len(calls)
    experiment.collect(config, settings(), "base")
    assert len(calls) == count  # Valid completed shards do not execute model.forward.
    path = experiment.analyze(config, settings())
    report = experiment.read_json(path)
    assert report["candidate_counts"]["test"] == 8
    assert report["layers"]["-1"]["cells"]["pooled"]["exposed_1_correct_1"]["n"] == 4
    directory = experiment.root(config, settings()) / "features/base"
    (directory / "shard_0000000.npz").unlink()
    experiment.collect(config, settings(), "base")
    assert len(calls) == count + 2  # Only the missing shard (5 rows, batch 3).
    (directory / "shard_0000000.npz").write_bytes(b"corrupt")
    with pytest.raises((ValueError, OSError)):
        experiment.collect(config, settings(), "base")


@pytest.mark.parametrize("change", [{"rank": 0}, {"layers": [-1, -1]}, {"run_name": "../unsafe"}])
def test_settings_reject_invalid_protocol(change):
    with pytest.raises(ValueError):
        experiment.validate_settings({**settings(), **change})
