import numpy as np
import pytest

from peft_probe.answer_dynamics import prediction_positions, select_facts, summarize, trace_answer


def test_prediction_positions_exclude_observed_token():
    assert prediction_positions(4, 3) == [3, 4, 5]
    with pytest.raises(ValueError):
        prediction_positions(0, 3)


def test_selection_keeps_entity_groups_and_excludes_test():
    facts = [dict(fact_id=f'{s}{a}{e}{r}', entity_id=f'{s}{a}{e}', detector_split=s,
                  adapter_assignment=a) for s in ('train', 'validation', 'test')
             for a in ('a', 'b') for e in range(5) for r in range(3)]
    chosen = select_facts(facts, 2, 42)
    assert len(chosen) == 24
    assert {f['detector_split'] for f in chosen} == {'train', 'validation'}
    assert chosen == select_facts(list(reversed(facts)), 2, 42)


def test_feature_response_to_instability():
    stable = dict(logprob=[[-2., -2.], [-1., -1.], [-.1, -.1]],
                  top1=[[False, False], [True, True], [True, True]],
                  top_ids=[[3, 3], [1, 2], [1, 2]], final_entropy=[.2, .2])
    result = summarize([stable] * 4, ['yes'] * 4, 2)
    assert result['agreement'] == 1
    assert result['support_std'] == 0
    assert result['emergence'] == .5
    assert result['persistence'] == pytest.approx(2 / 3)
    assert result['late_gain'] == pytest.approx(.9)
    assert summarize([stable] * 4, ['yes', 'no', 'yes', 'no'], 2)['agreement'] == pytest.approx(1 / 3)


def test_trace_uses_preceding_states_and_does_not_renormalize_final():
    import torch
    from types import SimpleNamespace
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.norm_calls = 0
            self.model = SimpleNamespace(norm=self.norm)
        def norm(self, x):
            self.norm_calls += 1
            return x
        def get_output_embeddings(self):
            return lambda x: x
        def forward(self, inputs, **kwargs):
            h = torch.zeros(1, inputs.shape[1], 5)
            # Correct predictions ONLY at preceding positions 1,2.
            h[0, 1, 3] = 8
            h[0, 2, 4] = 8
            return SimpleNamespace(hidden_states=(h, h, h))
    model = Fake()
    result = trace_answer(model, model, [1, 2], [3, 4], [1, 2])
    assert result['top1'] == [[True, True], [True, True]]
    assert model.norm_calls == 1
    assert np.isfinite(result['logprob']).all()


def test_analysis_cross_adapter_and_provenance(tmp_path):
    from types import SimpleNamespace
    from peft_probe.answer_dynamics import GROUPS, analyze, digest, write_json, read_json
    names = set(n for group in GROUPS.values() for n in group)
    config = {'experiment': {'output_dir': str(tmp_path)}}
    root = tmp_path / 'answer_dynamics_v1'
    for source in ('adapter_a', 'adapter_b'):
        ids = [f'{split}{i}' for split in ('train', 'validation') for i in range(12)]
        meta = dict(config=config, facts='fixed', selection=ids, seed=42, layers=[1, 2],
                    model_commit='fixed', local_weights=None, torch='test', code='test')
        write_json(root / source / 'manifest.json', meta)
        write_json(root / source / '_SUCCESS.json', dict(provenance=digest(meta), rows=len(ids)))
        for split in ('train', 'validation'):
            for i in range(12):
                fid = f'{split}{i}'
                write_json(root / source / (fid + '.json'), dict(provenance=digest(meta), source=source,
                    fact_id=fid, entity_id=fid, split=split, correct=i % 2,
                    features={n: float(i % 2) for n in names}))
    analyze(config, SimpleNamespace(seed=42, bootstrap_samples=10))
    reports = read_json(root / 'development_metrics.json')['reports']
    assert set(reports) == {'adapter_a/self', 'adapter_a/cross', 'adapter_b/self', 'adapter_b/cross'}
    assert reports['adapter_a/cross']['methods']['combined']['auroc'] == 1
    write_json(root / 'adapter_b' / '_SUCCESS.json', {})
    with pytest.raises(ValueError, match='Incomplete'):
        analyze(config, SimpleNamespace(seed=42, bootstrap_samples=10))
