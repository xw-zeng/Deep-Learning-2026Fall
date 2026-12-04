"""Paired, match/deal-cluster uncertainty; no independent-action pseudoreplication."""
from project import read_json
import pathlib, json, csv
O = pathlib.Path(__file__).resolve().parent

def read(p):
    return read_json(p)

def save(p, x):
    (O / p).write_text(json.dumps(x, indent=2), encoding='utf8')

def main():
    import numpy as np
    s = read('confirmation_selection.json')
    seeds = s['seeds']
    names = s['names']
    rng = np.random.default_rng(202611126)
    rr = {(n, z): read(f'confirm_{n}_s{z}_results.json') for n in names for z in seeds}
    assert len({r['sample_order_sha256'] for r in rr.values()}) == 1
    h = read('confirmation_heldout.json')
    vv = {(r['name'], r['seed']): r['validation'] for r in h['runs']}
    ids = [r['match_id'] for r in vv['baseline', seeds[0]]['per_match']]
    assert all(([r['match_id'] for r in v['per_match']] == ids for v in vv.values()))
    boots = rng.integers(0, len(ids), (20000, len(ids)))
    comparisons = {}
    tq = []
    for name in names:
        entry = {'per_seed': [], 'validation_differences': {}, 'conditional_on_training_seeds': seeds}
        for z in seeds:
            r, b = (rr[name, z], rr['baseline', z])
            entry['per_seed'].append({'seed': z, 'training_seconds': r['training_seconds'], 'speedup': b['training_seconds'] / r['training_seconds'], 'time_saved_fraction': 1 - r['training_seconds'] / b['training_seconds'], 'parameters': r['parameters'], 'peak_allocated_mib': r['peak_allocated_mib'], 'prediction_candidate': vv[name, z]['mean'], 'prediction_baseline': vv['baseline', z]['mean']})
            target = b['validation'][-1]['mean']
            reached = [v for v in r['validation'] if v['mean']['mse_half'] <= target['mse_half'] * 1.05 and v['mean']['cql'] <= target['cql'] + 0.05 and (v['mean']['action_accuracy'] >= target['action_accuracy'] - 0.01)]
            tq.append({'name': name, 'seed': z, 'reached': bool(reached), 'first_observed_training_seconds': reached[0]['training_seconds'] if reached else None, 'first_observed_samples': reached[0]['samples'] if reached else None, 'observed_budget_seconds': r['training_seconds'], 'target': target, 'definition': 'all three prediction tolerances versus this seed baseline final screen50 metrics; checkpoint-observed time, no interpolation; not time to playing strength'})
        for metric in ('mse_half', 'cql', 'action_accuracy', 'next_rank_ce'):
            a = np.array([[r[metric] for r in vv[name, z]['per_match']] for z in seeds])
            b = np.array([[r[metric] for r in vv['baseline', z]['per_match']] for z in seeds])
            delta = (a - b).mean(0)
            ci = np.quantile(delta[boots].mean(1), [0.025, 0.975])
            am = float(a.mean())
            bm = float(b.mean())
            entry['validation_differences'][metric] = {'candidate_mean': am, 'baseline_mean': bm, 'difference': float(delta.mean()), 'paired_match_bootstrap_95ci': ci.tolist()}
        d = entry['validation_differences']
        entry['within_point_estimate_tolerances'] = d['mse_half']['candidate_mean'] <= d['mse_half']['baseline_mean'] * 1.05 and d['cql']['difference'] <= 0.05 and (d['action_accuracy']['difference'] >= -0.01)
        a = np.array([[r['mse_half'] for r in vv[name, z]['per_match']] for z in seeds])
        b = np.array([[r['mse_half'] for r in vv['baseline', z]['per_match']] for z in seeds])
        excess = (a - 1.05 * b).mean(0)
        mse_upper = float(np.quantile(excess[boots].mean(1), 0.975))
        entry['mse_relative_tolerance_excess_upper95'] = mse_upper
        entry['all_marginal_95ci_support_tolerances'] = mse_upper <= 0 and d['cql']['paired_match_bootstrap_95ci'][1] <= 0.05 and (d['action_accuracy']['paired_match_bootstrap_95ci'][0] >= -0.01)
        comparisons[name] = entry
    out = {'completed': True, 'same_sample_order': True, 'heldout_match_count': len(ids), 'prediction_comparisons': comparisons, 'observed_time_to_prediction_quality': tq, 'uncertainty_note': 'Paired 20,000 cluster bootstrap resamples of validation games, averaged across two fixed training seeds. Individual intervals are marginal, not simultaneous; training-seed population uncertainty is not estimated.'}
    if (O / 'arena_results.json').exists():
        ar = read('arena_results.json')
        rows = ar['records']
        deals = sorted({r['deal'] for r in rows})
        index = {(r['name'], r['training_seed'], r['deal'], r['seat']): r for r in rows}
        bb = rng.integers(0, len(deals), (20000, len(deals)))
        p = read('protocol.json')['arena_plan']
        out['arena'] = {}
        for name in names:
            points = np.array([[[index[name, z, d, k]['points'] for k in range(4)] for d in deals] for z in seeds])
            base = np.array([[[index['baseline', z, d, k]['points'] for k in range(4)] for d in deals] for z in seeds])
            delta = (points - base).mean((0, 2))
            ci = np.quantile(delta[bb].mean(1), [0.025, 0.975])
            rs = [r for r in rows if r['name'] == name]
            margin = p['placement_point_noninferiority_margin']
            out['arena'][name] = {'games': len(rs), 'mean_points': float(points.mean()), 'mean_rank': float(np.mean([r['rank'] for r in rs])), 'rank_counts': [sum((r['rank'] == k for r in rs)) for k in range(1, 5)], 'paired_points_difference': float(delta.mean()), 'paired_deal_cluster_95ci': ci.tolist(), 'noninferiority_margin': margin, 'decision': 'self_reference' if name == 'baseline' else 'supported_in_this_pilot' if ci[0] >= -margin else 'inferior_beyond_margin_in_this_pilot' if ci[1] < -margin else 'inconclusive', 'independent_deal_clusters': len(deals), 'per_training_seed': [{'seed': z, 'mean_points': float(points[i].mean()), 'paired_points_difference': float((points[i] - base[i]).mean())} for i, z in enumerate(seeds)]}
        out['arena_uncertainty_note'] = 'Resample entire deal clusters, preserving all four seats and both training-seed pairs. Conditional on this one frozen opponent and two training initializations. Eight deals provide limited precision; no significant difference is not equivalence.'
    save('confirmation_analysis.json', out)
    print(json.dumps({'comparisons': comparisons, 'arena': out.get('arena')}, indent=2))
if __name__ == '__main__':
    main()
