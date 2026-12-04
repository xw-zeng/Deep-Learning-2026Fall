"""Frozen paired analysis for Huber versus the existing A model."""
from project import read_json
import pathlib, json, hashlib, csv, time, sys, numpy as np
O = pathlib.Path(__file__).resolve().parent
AB = O.parent / 'label_ab_20261113'
EFF = O.parent / 'training_efficiency_20261112'

def read(p):
    return read_json(p)

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def save(n, x):
    p = O / n
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(x, indent=2, ensure_ascii=False), encoding='utf8')
    t.replace(p)

def location(a, z):
    return (O, f'confirm_huber_A_s{z}') if a == 'H' else (EFF, f'confirm_combined_impl_s{z}')

def pair(rows, seeds, deals, rngseed):
    ix = {(r['arm'], r['training_seed'], r['deal'], r['seat']): r for r in rows}
    assert len(ix) == len(rows) == 512 and set(ix) == {(a, z, d, k) for a in ('A', 'H') for z in seeds for d in deals for k in range(4)}
    arrays = {a: np.array([[[ix[a, z, d, k]['points'] for k in range(4)] for d in deals] for z in seeds]) for a in ('A', 'H')}
    delta = arrays['H'] - arrays['A']
    clusters = delta.mean((0, 2))
    boots = np.random.default_rng(rngseed).integers(0, 32, (20000, 32))
    return {'mean': float(clusters.mean()), 'paired_deal_95ci': np.quantile(clusters[boots].mean(1), [0.025, 0.975]).tolist(), 'per_seed': [{'seed': z, 'difference': float(delta[i].mean())} for i, z in enumerate(seeds)]}

def verify_games(rows, cached=False):
    for r in rows:
        if cached:
            start = 202611400 + (r['deal'] - 202611400) // 8 * 8
            path = AB / 'games' / f"{r['arm']}_s{r['training_seed']}_d{start}" / f"{r['deal']}_20261113_{'abcd'[r['seat']]}.json.gz"
        else:
            path = r['log_path']
        assert sha(path) == r['sha256'] and r['points'] == [3, 1.5, 0, -4.5][r['rank'] - 1]

def main(final=False):
    p = read(O / 'protocol.json')
    seeds = p['confirmation_seeds']
    for n, h in read(O / 'execution_sources.json')['sha256'].items():
        assert sha(O / n) == h
    assert read(O / 'preflight.json')['passed'] and sha(O / 'rewards.npz') == sha(EFF / 'rewards.npz') and (sha(O / 'dataset.json') == sha(EFF / 'dataset.json'))
    tr = {(a, z): read(location(a, z)[0] / (location(a, z)[1] + '_results.json')) for a in ('A', 'H') for z in seeds}
    assert len({r['sample_order_sha256'] for r in tr.values()}) == 1
    for z in seeds:
        a, h = (tr['A', z], tr['H', z])
        assert h['initial_digests'] == a['initial_digests'] and h['config'] == a['config'] and (h['samples'] == 524288) and (h['amp_skips'] == 0) and (h['data_cursor']['distinct_matches'] == 800)
    v = read(O / 'validation_results.json')
    assert v['completed']
    vv = {(r['arm'], r['seed']): r for r in v['records']}
    assert len(vv) == 4
    ids = [r['match_id'] for r in vv['A', seeds[0]]['per_match']]
    for (a, z), r in vv.items():
        root, tag = location(a, z)
        assert r['weights_and_buffers_unchanged'] and sha(root / (tag + '_n524288.pth')) == r['checkpoint_sha256'] and ([x['match_id'] for x in r['per_match']] == ids)
    vm = {}
    vb = np.random.default_rng(p['analysis']['validation_bootstrap_seed']).integers(0, 50, (20000, 50))
    for metric in ('action_accuracy', 'mse_half_A', 'cql', 'next_rank_ce', 'chosen_q_mean', 'chosen_q_rms'):
        arr = {a: np.array([[r[metric] for r in vv[a, z]['per_match']] for z in seeds]) for a in ('A', 'H')}
        delta = (arr['H'] - arr['A']).mean(0)
        vm[metric] = {a: float(x.mean()) for a, x in arr.items()}
        vm[metric]['H_minus_A'] = {'mean': float(delta.mean()), 'paired_match_95ci': np.quantile(delta[vb].mean(1), [0.025, 0.975]).tolist()}
    old = read(AB / 'arena_results.json')
    cached = [r for r in old['records'] if r['arm'] == 'A']
    new = read(O / 'arena_exploration.json')
    assert len(cached) == len(new['records']) == 256 and new['completed'] and (new['opponent_sha256'] == old['opponent_sha256']) and (new['source_sha256'] == sha(O / 'evaluate_huber.py')) and (new['protocol_sha256'] == sha(O / 'protocol.json'))
    verify_games(cached, True)
    verify_games(new['records'])
    rows = cached + new['records']
    explore = pair(rows, seeds, list(range(202611400, 202611432)), p['analysis']['exploration_bootstrap_seed'])
    accuracy = bool(vm['action_accuracy']['H_minus_A']['mean'] >= -0.01)
    both = all((r['difference'] > 0 for r in explore['per_seed']))
    gate = bool(accuracy and both)
    decision = {'run_fresh_confirmation': gate, 'validation_accuracy_guard': accuracy, 'both_seed_exploratory_points_above_A': both, 'interpretation': 'Predeclared screen on viewed deals; not an independent confirmation', 'protocol_sha256': sha(O / 'protocol.json')}
    save('screen_decision.json', decision)
    save('validation_comparisons.json', vm)
    save('exploratory_comparisons.json', explore)
    table = []
    for a in ('A', 'H'):
        games = [r for r in rows if r['arm'] == a]
        ranks = np.array([r['rank'] for r in games])
        table.append({'arm': a, 'regression_loss': '0.5*MSE' if a == 'A' else 'Huber delta1', 'training_minutes': float(np.mean([tr[a, z]['training_seconds'] for z in seeds]) / 60), 'action_accuracy_percent': vm['action_accuracy'][a] * 100, 'common_half_mse': vm['mse_half_A'][a], 'cql': vm['cql'][a], 'next_rank_ce': vm['next_rank_ce'][a], 'mean_rank': float(ranks.mean()), 'mean_points': float(np.mean([r['points'] for r in games])), 'first_rate_percent': float((ranks == 1).mean() * 100), 'last_rate_percent': float((ranks == 4).mean() * 100), 'exploratory_games': 256})
    curves = [{'arm': a, 'seed': z, 'samples': x['samples'], 'training_seconds': x['training_seconds'], 'action_accuracy': x['mean']['action_accuracy'], 'cql': x['mean']['cql'], 'common_half_mse': x['mean']['mse_half'], 'next_rank_ce': x['mean']['next_rank_ce']} for (a, z), r in tr.items() for x in r['validation']]
    for filename, rs in (('comparison.csv', table), ('learning_curves.csv', curves)):
        with (O / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    if not final:
        print(json.dumps({'table': table, 'exploratory': explore, 'gate': decision}, indent=2))
        return
    fresh = None
    eligible = False
    if gate:
        fresh0 = read(O / 'arena_fresh.json')
        assert fresh0['completed'] and len(fresh0['records']) == 512 and (fresh0['opponent_sha256'] == old['opponent_sha256']) and (fresh0['source_sha256'] == sha(O / 'evaluate_huber.py')) and (fresh0['protocol_sha256'] == sha(O / 'protocol.json'))
        verify_games(fresh0['records'])
        assert not {r['deal'] for r in rows} & {r['deal'] for r in fresh0['records']}
        fresh = pair(fresh0['records'], seeds, list(range(202611800, 202611832)), 202611173)
        eligible = bool(fresh['paired_deal_95ci'][0] > 0 and all((r['difference'] > 0 for r in fresh['per_seed'])) and accuracy)
    else:
        assert not (O / 'arena_fresh.json').exists()
    traces = {}
    for z in seeds:
        rs = [json.loads(line) for line in (O / f'confirm_huber_A_s{z}_trace.jsonl').read_text(encoding='utf8').splitlines()]
        assert len(rs) == 1024
        traces[str(z)] = {'mean_huber_tail_fraction': float(np.mean([r['huber_tail_fraction'] for r in rs])), 'mean_gradient_norm': float(np.mean([r['gradient_norm'] for r in rs])), 'mean_regression_half_mse': float(np.mean([r['mse_half'] for r in rs])), 'mean_huber_loss': float(np.mean([r['huber_loss'] for r in rs]))}
    result = {'completed': True, 'table': table, 'validation_comparisons': vm, 'exploratory_H_minus_A': explore, 'screen_gate': decision, 'fresh_confirmation_H_minus_A': fresh, 'data_expansion_eligible': eligible, 'descriptive_training_trace': traces, 'new_training_runs': 2, 'cached_training_runs': 2, 'new_exploratory_games': 256, 'cached_exploratory_games': 256, 'new_fresh_games': 512 if fresh else 0, 'limits': 'Exploration reuses viewed deals; only conditional fresh games provide independent confirmation.32 deal clusters, two fixed training initializations, one opponent, reused development data; not full-data/converged performance.'}
    save('analysis.json', result)
    save('final_audit.json', {'passed': True, 'same_labels_inputs_initial_weights_sample_order_and_config': True, 'delta_fixed_before_training': 1.0, 'new_H_training_runs': 2, 'cached_A_training_runs': 2, 'new_game_hashes_verified': 256 + (512 if fresh else 0), 'cached_game_hashes_verified': 256, 'frozen_sources_unchanged': True, 'test_untouched': True, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    print(json.dumps({'completed': True, 'table': table, 'exploratory': explore, 'fresh': fresh, 'expansion_eligible': eligible}, indent=2))
if __name__ == '__main__':
    main(len(sys.argv) > 1 and sys.argv[1] == 'final')
