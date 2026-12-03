from copy import deepcopy

import numpy as np
import pytest

from peft_probe.dynamics_matched import METHODS, auc, evaluate, match_pairs, measurements


def row(fid, correct, logprob, entropy=0., relation='birthplace', length=3):
    return dict(fact_id=fid, entity_id=fid, correct=correct, relation=relation,
        features=dict(logprob=logprob, entropy=entropy, answer_length=length),
        scores={m: float(correct) for m in METHODS}, traces=[{'logprob': [[-1.], [-.1]]}])


def test_matching_maximizes_count_without_replacement():
    # Greedy nearest-neighbour could consume n1 for p1, leaving p2 unmatched.
    rows = [row('p1', 1, .1), row('p2', 1, -.1), row('n1', 0, 0), row('n2', 0, .3)]
    pairs = match_pairs(rows, np.ones(2), .21)
    assert len(pairs) == 2
    assert len({p for p, n in pairs}) == len({n for p, n in pairs}) == 2
    assert {(rows[p]['fact_id'], rows[n]['fact_id']) for p, n in pairs} == {('p1', 'n2'), ('p2', 'n1')}


def test_match_enforces_each_confidence_bound_relation_and_length():
    rows = [row('p', 1, 0), row('entropy', 0, 0, entropy=.3),
            row('length', 0, 0, length=4), row('relation', 0, 0, relation='occupation'),
            row('valid', 0, .1, entropy=.1)]
    assert match_pairs(rows, np.ones(2), .25) == [(0, 4)]
    changed = deepcopy(rows)
    for r in changed:
        r['scores'] = {m: 9000 for m in METHODS}
    assert match_pairs(changed, np.ones(2), .25) == [(0, 4)]


def test_ties_and_frozen_score_orientation():
    assert auc([0, 1], [1, 1]) == .5
    assert auc([0, 1], [1, 0]) == 0
    assert auc([0, 0], [1, 0]) is None
    rows = [row('p', 1, 0), row('n', 0, 0)]
    rows[0]['scores']['dynamics'] = 0
    rows[1]['scores']['dynamics'] = 1
    result = measurements(rows, [(0, 1)])
    assert result['dynamics']['pair_accuracy'] == 0


def test_empty_matches_report_insufficient_overlap():
    result = evaluate([row('p', 1, 0), row('n', 0, 9)], np.ones(2), .25, 10, 42)
    assert result['n_pairs'] == 0
    assert result['small_sample']
    assert result['methods']['dynamics']['auroc'] is None
    assert result['methods']['dynamics']['auroc_ci95'] is None


def test_entity_bootstrap_repeatable_and_paired():
    rows = [row(str(i), i % 2, .001*i) for i in range(20)]
    for r in rows:
        r['entity_id'] = str(int(r['fact_id']) // 2)
    result = evaluate(rows, np.ones(2), .25, 20, 42)
    assert result == evaluate(rows, np.ones(2), .25, 20, 42)
    assert result['n_pairs'] == 10
    assert result['n_entities'] == 10
    assert result['dynamics_minus_confidence']['auroc']['ci95'] == [0, 0]


def input_fixture():
    from peft_probe.dynamics_matched import digest
    objects = {'detectors.json': {}, 'development_predictions.json': {}, 'development_metrics.json': {'inputs': {}}}
    for source in ('adapter_a', 'adapter_b'):
        meta = dict(config={}, facts='fixed', selection=['train0', 'val0', 'train1', 'val1'],
                    seed=42, layers=[1, 2], model_commit='fixed', local_weights=None, torch='test', code='test')
        objects[source + '/manifest.json'] = meta
        objects[source + '/_SUCCESS.json'] = dict(provenance=digest(meta), rows=4)
        objects['development_metrics.json']['inputs'][source] = digest(meta)
        pred = []
        for i in range(2):
            for split in ('train', 'validation'):
                fid = ('train' if split == 'train' else 'val') + str(i)
                r = row(fid, i, -i - .1, i + .1)
                r.update(provenance=digest(meta), source=source, split=split,
                         gold='yes', answers=['yes' if i else 'no'] * 4, truncated=[False]*4)
                r['features']['agreement'] = 1.
                r['scores'] = {m:.5 for m in METHODS}
                r['scores'].update(raw_logprob=r['features']['logprob'], negative_entropy=-r['features']['entropy'])
                objects[source + '/' + fid + '.json'] = r
                if split == 'validation':
                    pred.append({k:r[k] for k in ('fact_id', 'entity_id', 'correct', 'scores')})
        objects['development_predictions.json'][source + '/cross'] = pred
        for m in METHODS:
            if m not in ('raw_logprob', 'negative_entropy'):
                objects['detectors.json'][source + '/' + m] = dict(names=['logprob'], mean=[0.], scale=[1.], coef=[0.], intercept=0.)
    return objects


def test_validation_rejects_changed_scores_and_grade():
    from peft_probe.dynamics_matched import validated_rows
    objects = input_fixture()
    cases, _ = validated_rows(objects.__getitem__)
    assert set(cases) == {'adapter_a/cross', 'adapter_b/cross'}
    changed = deepcopy(objects)
    changed['development_predictions.json']['adapter_a/cross'][0]['scores']['dynamics'] = .9
    with pytest.raises(ValueError, match='Frozen detector'):
        validated_rows(changed.__getitem__)
    changed = deepcopy(objects)
    changed['adapter_a/val0.json']['correct'] = 1
    with pytest.raises(ValueError, match='grade'):
        validated_rows(changed.__getitem__)


def test_validation_rejects_entity_overlap():
    from peft_probe.dynamics_matched import validated_rows
    objects = input_fixture()
    objects['adapter_a/val0.json']['entity_id'] = 'train0'
    with pytest.raises(ValueError, match='Entity leakage'):
        validated_rows(objects.__getitem__)
