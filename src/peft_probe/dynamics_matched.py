"""CPU-only exploratory audit of frozen dynamics detectors; never refits a probe."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.stats import rankdata

from .config import load_config, output_dir
from .exposure_correctness import digest, read_json, write_json
from .exposure_followup import normalize_answer

METHODS = ("dynamics", "confidence", "stability", "combined", "raw_logprob", "negative_entropy", "length")
CALIPERS = (.1, .25, .5)  # .25 primary; others sensitivity, never select by outcome


def read_inputs(root=None, archive=None):
    if archive:
        with tarfile.open(archive) as handle:
            objects = {}
            for member in handle.getmembers():
                if not member.isfile() or not member.name.endswith('.json'):
                    continue
                parts = member.name.split('/')
                if 'answer_dynamics_v1' not in parts:
                    continue
                name = '/'.join(parts[parts.index('answer_dynamics_v1') + 1:])
                if name in objects:
                    raise ValueError('Duplicate archive path')
                objects[name] = json.load(handle.extractfile(member))
        return objects.__getitem__
    return lambda name: read_json(Path(root) / name)


def validated_rows(read):
    detectors = read('detectors.json')
    predictions = read('development_predictions.json')
    metrics = read('development_metrics.json')
    sources, manifests = {}, {}
    for source in ('adapter_a', 'adapter_b'):
        meta = read(source + '/manifest.json')
        manifests[source] = meta
        checksum = digest(meta)
        if read(source + '/_SUCCESS.json') != dict(provenance=checksum, rows=len(meta['selection'])):
            raise ValueError('Collection incomplete')
        if metrics['inputs'][source] != checksum:
            raise ValueError('Metrics provenance mismatch')
        rows = [read(source + '/' + fid + '.json') for fid in meta['selection']]
        if len({r['fact_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate fact')
        for fid, r in zip(meta['selection'], rows):
            if r['provenance'] != checksum or r['source'] != source or r['fact_id'] != fid:
                raise ValueError('Row provenance mismatch')
            if r['split'] not in ('train', 'validation'):
                raise ValueError('Only development train/validation permitted')
            correct = int(normalize_answer(r['answers'][0]) == normalize_answer(r['gold']))
            if r['correct'] != correct:
                raise ValueError('Stored grade mismatch')
            if r['features'] is not None:
                agree = np.mean([normalize_answer(a) == normalize_answer(r['answers'][0]) for a in r['answers'][1:]])
                if len(r['answers']) != 4 or not np.isclose(agree, r['features']['agreement']):
                    raise ValueError('Agreement mismatch')
                if not all(np.isfinite(v) for v in r['features'].values()):
                    raise ValueError('Nonfinite features')
        train_ids = {r['entity_id'] for r in rows if r['split'] == 'train'}
        if train_ids & {r['entity_id'] for r in rows if r['split'] == 'validation'}:
            raise ValueError('Entity leakage')
        sources[source] = rows
    for k in ('config', 'facts', 'selection', 'seed', 'layers', 'model_commit', 'local_weights', 'torch', 'code'):
        if manifests['adapter_a'][k] != manifests['adapter_b'][k]:
            raise ValueError('A/B protocol mismatch: ' + k)
    cases = {}
    for source, target in (('adapter_a', 'adapter_b'), ('adapter_b', 'adapter_a')):
        key = source + '/cross'
        val = [dict(r) for r in sources[target] if r['split'] == 'validation' and r['features'] is not None]
        saved = {r['fact_id']: r for r in predictions[key]}
        if len(saved) != len(predictions[key]) or set(saved) != {r['fact_id'] for r in val}:
            raise ValueError('Prediction coverage mismatch')
        for r in val:
            p = saved[r['fact_id']]
            if p['correct'] != r['correct'] or p['entity_id'] != r['entity_id']:
                raise ValueError('Prediction label mismatch')
            for method in METHODS:
                if method == 'raw_logprob':
                    score = r['features']['logprob']
                elif method == 'negative_entropy':
                    score = -r['features']['entropy']
                else:
                    model = detectors[source + '/' + method]
                    x = np.array([r['features'][n] for n in model['names']])
                    score = expit(((x - model['mean']) / model['scale']) @ model['coef'] + model['intercept'])
                if not np.isclose(score, p['scores'][method], rtol=1e-6, atol=1e-8):
                    raise ValueError('Frozen detector score mismatch')
            r['scores'] = p['scores']
        train = [r for r in sources[source] if r['split'] == 'train' and r['features'] is not None]
        if {r['entity_id'] for r in train} & {r['entity_id'] for r in val}:
            raise ValueError('Cross-adapter entity leakage')
        confidence = np.array([[r['features'][k] for k in ('logprob', 'entropy')] for r in train])
        scale = confidence.std(0)
        if np.any(scale <= 1e-12):
            raise ValueError('Degenerate training confidence scale')
        cases[key] = (val, scale)
    return cases, dict(manifests={s: digest(m) for s, m in manifests.items()},
                       predictions=digest(predictions), detectors=digest(detectors), layers=manifests['adapter_a']['layers'])


def match_pairs(rows, scale, caliper):
    """Maximum-cardinality, minimum-distance match; no detector score is used.

    Correct/incorrect pairs must share relation and exact answer token count, and
    differ by <= caliper source-training SD in EACH of logprob and entropy.
    No replacement. Bootstrap copies are distinct sampling units.
    """
    strata = defaultdict(lambda: [[], []])
    for i, r in enumerate(rows):
        strata[(r['relation'], r['features']['answer_length'])][r['correct']].append(i)
    pairs = []
    for _, (neg, pos) in sorted(strata.items()):
        if not pos or not neg:
            continue
        pos = sorted(pos, key=lambda i: (rows[i]['fact_id'], i))
        neg = sorted(neg, key=lambda i: (rows[i]['fact_id'], i))
        def matrix(indices):
            return np.array([[rows[i]['features'][k] for k in ('logprob', 'entropy')] for i in indices])
        gaps = np.abs(matrix(pos)[:, None, :] - matrix(neg)[None, :, :]) / scale
        valid = (gaps <= caliper).all(2)
        distance = np.linalg.norm(gaps, axis=2)
        penalty = (len(pos) + 1) * (1 + 2 * caliper)
        costs = np.full((len(pos), len(neg) + len(pos)), penalty)
        costs[:, :len(neg)] = np.where(valid, distance, penalty * 3)
        ii, jj = linear_sum_assignment(costs)
        pairs.extend((pos[i], neg[j]) for i, j in zip(ii, jj) if j < len(neg) and valid[i, j])
    return pairs


def auc(y, scores):
    y = np.asarray(y)
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if not npos or not nneg:
        return None
    return float((rankdata(scores)[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def measurements(rows, pairs=None):
    selected = rows if pairs is None else [rows[i] for p in pairs for i in p]
    out = {}
    for m in METHODS:
        out[m] = {'auroc': auc([r['correct'] for r in selected], [r['scores'][m] for r in selected])}
        if pairs is not None:
            gaps = np.array([rows[p]['scores'][m] - rows[n]['scores'][m] for p, n in pairs])
            out[m]['pair_accuracy'] = float(np.mean((gaps > 0) + .5 * (gaps == 0))) if len(gaps) else None
    return out


def evaluate(rows, scale, caliper, samples, seed):
    pairs = None if caliper is None else match_pairs(rows, scale, caliper)
    point = measurements(rows, pairs)
    groups = defaultdict(list)
    for r in rows:
        groups[r['entity_id']].append(r)
    entities = sorted(groups)
    rng = np.random.default_rng(seed)
    boot = defaultdict(list)
    pair_counts = []
    for _ in range(samples):
        draw = [r for i in rng.integers(len(entities), size=len(entities)) for r in groups[entities[i]]]
        bp = None if caliper is None else match_pairs(draw, scale, caliper)
        if bp is not None:
            pair_counts.append(len(bp))
        values = measurements(draw, bp)
        for method, stats in values.items():
            for metric, v in stats.items():
                if v is not None:
                    boot[(method, metric)].append(v)
        for metric in values['dynamics']:
            if values['dynamics'][metric] is not None:
                boot[('difference', metric)].append(values['dynamics'][metric] - values['confidence'][metric])
    for m, stats in point.items():
        for metric in list(stats):
            values = boot[(m, metric)]
            stats[metric + '_ci95'] = np.quantile(values, [.025, .975]).tolist() if values and stats[metric] is not None else None
    difference = {}
    for metric in ('auroc', 'pair_accuracy') if pairs is not None else ('auroc',):
        value = point['dynamics'][metric]
        difference[metric] = dict(mean=None if value is None else value - point['confidence'][metric],
            ci95=np.quantile(boot[('difference', metric)], [.025, .975]).tolist() if boot[('difference', metric)] and value is not None else None)
    selected = rows if pairs is None else [rows[i] for p in pairs for i in p]
    result = dict(n=len(selected), n_correct=sum(r['correct'] for r in selected),
        n_entities=len({r['entity_id'] for r in selected}), methods=point,
        dynamics_minus_confidence=difference, valid_bootstrap_draws=len(boot[('dynamics', 'auroc')]))
    if pairs is not None:
        details = [dict(correct=rows[p]['fact_id'], incorrect=rows[n]['fact_id'],
            correct_entity=rows[p]['entity_id'], incorrect_entity=rows[n]['entity_id'],
            standardized_gaps=[abs(rows[p]['features'][k] - rows[n]['features'][k]) / scale[j] for j, k in enumerate(('logprob', 'entropy'))]) for p, n in pairs]
        result.update(n_pairs=len(pairs), pairs=details, caliper=caliper,
            small_sample=len(pairs) < 20, bootstrap_pair_count_ci95=np.quantile(pair_counts, [.025, .975]).tolist(),
            confidence_balance={k: dict(mean_standardized_pair_gap=float(np.mean([d['standardized_gaps'][j] for d in details])),
                max_standardized_pair_gap=float(max(d['standardized_gaps'][j] for d in details))) for j, k in enumerate(('logprob', 'entropy'))} if pairs else {})
    if selected:
        result['descriptive_traces'] = {}
        for c in (0, 1):
            subset = [r for r in selected if r['correct'] == c]
            if subset:
                result['descriptive_traces'][str(c)] = dict(n=len(subset),
                    mean_layer_logprob=np.mean([np.mean(r['traces'][0]['logprob'], axis=1) for r in subset], axis=0).tolist(),
                    feature_means={k:float(np.mean([r['features'][k] for r in subset])) for k in subset[0]['features']})
    return result


def run(read, destination, samples=500, seed=42):
    cases, inputs = validated_rows(read)
    report = dict(status='exploratory post-hoc development audit; no refitting or new confirmation',
        protocol=dict(primary_caliper=.25, sensitivity_calipers=[.1, .5],
            match_on=['relation', 'exact answer token count', 'logprob', 'entropy'],
            scale='source-adapter detector-training SD; separate bound on each confidence feature',
            bootstrap='resample target validation entities and recompute matching in every draw',
            bootstrap_samples=samples, seed=seed, small_sample_flag='fewer than 20 pairs; heuristic, not a power calculation'),
        inputs=inputs, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), directions={})
    for key, (val, scale) in cases.items():
        stable = [r for r in val if r['features']['agreement'] == 1 and not any(r['truncated'])]
        section = dict(n_validation=len(val), n_stable=len(stable), n_stable_correct=sum(r['correct'] for r in stable),
            n_stable_incorrect=sum(not r['correct'] for r in stable), training_confidence_scale=scale.tolist(),
            all_validation=evaluate(val, scale, None, samples, seed),
            stable_unmatched=evaluate(stable, scale, None, samples, seed), matched={})
        for c in CALIPERS:
            section['matched'][str(c)] = evaluate(stable, scale, c, samples, seed)
        report['directions'][key] = section
        print(f'{key}: {len(stable)} stable, {section["matched"]["0.25"]["n_pairs"]} primary matched pairs', flush=True)
    destination = Path(destination)
    write_json(destination / 'matched_metrics.json', report)
    lines = ['# Frozen dynamics: confidence-matched audit', '', report['status'], '',
             'Primary caliper: 0.25 training SD per confidence feature. Both answers must remain unchanged across paraphrases.', '',
             '| Transfer | Subset | N | Dynamics AUROC | Confidence AUROC | Dynamics paired accuracy |',
             '|---|---|---:|---:|---:|---:|']
    def fmt(v):
        return 'NA' if v is None else f'{v:.4f}'
    for key, section in report['directions'].items():
        for label, result in [('stable unmatched', section['stable_unmatched'])] + [('matched '+k, v) for k, v in section['matched'].items()]:
            m = result['methods']
            lines.append(f'| {key} | {label} | {result["n"]} | {fmt(m["dynamics"]["auroc"])} | {fmt(m["confidence"]["auroc"])} | {fmt(m["dynamics"].get("pair_accuracy"))} |')
    lines += ['', 'See matched_metrics.json for paired differences, entity-bootstrap intervals, pair IDs, balance and layer traces.',
              'Small or empty matched sets mean insufficient confidence overlap; they do not prove absence of a signal.',
              'Matching uses correctness labels for a diagnostic subset, not a deployable selection rule. No novelty or real-data transfer claim follows.']
    (destination / 'matched_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config')
    source.add_argument('--archive', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error('--bootstrap-samples must be positive')
    root = output_dir(load_config(args.config)) / 'answer_dynamics_v1' if args.config else None
    if root is None and args.output is None:
        parser.error('--archive requires --output')
    destination = args.output if args.output else root / 'matched_audit_v1'
    run(read_inputs(root, args.archive), destination, args.bootstrap_samples, args.seed)
    print(destination / 'matched_metrics.json')


if __name__ == '__main__':
    main()
