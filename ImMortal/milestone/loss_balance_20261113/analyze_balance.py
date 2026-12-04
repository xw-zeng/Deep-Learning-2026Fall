"""Preregistered four-cell paired analysis and single-candidate selection."""
from project import read_json
import pathlib, json, hashlib, csv, sys, time, numpy as np
O = pathlib.Path(__file__).resolve().parent
P = O.parent
EFF = P / 'training_efficiency_20261112'
AB = P / 'label_ab_20261113'
H = P / 'loss_huber_20261113'
ARMS = ('A', 'H', 'M1', 'H1')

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
    root, name = (EFF, 'combined_impl') if a == 'A' else (H, 'huber_A') if a == 'H' else (O, a)
    return (root, f'confirm_{name}_s{z}')

def interval(delta, seed):
    clusters = delta.mean((0, 2)) if delta.ndim == 3 else delta.mean(0)
    n = len(clusters)
    boots = np.random.default_rng(seed).integers(0, n, (20000, n))
    return {'mean': float(clusters.mean()), 'paired_cluster_95ci': np.quantile(clusters[boots].mean(1), [0.025, 0.975]).tolist(), 'per_seed': delta.reshape(len(delta), -1).mean(1).tolist()}

def game_arrays(rows, arms, seeds, deals):
    ix = {(r['arm'], r['training_seed'], r['deal'], r['seat']): r for r in rows}
    assert len(ix) == len(rows) and set(ix) == {(a, z, d, k) for a in arms for z in seeds for d in deals for k in range(4)}
    for r in rows:
        path = r.get('log_path')
        if path is None:
            start = 202611400 + (r['deal'] - 202611400) // 8 * 8
            path = AB / 'games' / f"A_s{r['training_seed']}_d{start}" / f"{r['deal']}_20261113_{'abcd'[r['seat']]}.json.gz"
        assert sha(path) == r['sha256'] and r['points'] == [3, 1.5, 0, -4.5][r['rank'] - 1]
    return {a: np.array([[[ix[a, z, d, k]['points'] for k in range(4)] for d in deals] for z in seeds]) for a in arms}

def main(final=False):
    p = read(O / 'protocol.json')
    seeds = p['confirmation_seeds']
    for name, h in read(O / 'execution_sources.json')['sha256'].items():
        assert sha(O / name) == h
    assert sha(O / 'rewards.npz') == sha(EFF / 'rewards.npz') and sha(O / 'dataset.json') == sha(EFF / 'dataset.json')
    tr = {(a, z): read(location(a, z)[0] / (location(a, z)[1] + '_results.json')) for a in ARMS for z in seeds}
    assert len({r['sample_order_sha256'] for r in tr.values()}) == 1
    for (a, z), r in tr.items():
        assert r['passed'] and r['samples'] == 524288 and (r['amp_skips'] == 0) and (r['initial_digests'] == tr['A', z]['initial_digests']) and (r['config'] == tr['A', z]['config']) and (r['data_cursor']['distinct_matches'] == 800)
        if a in ('M1', 'H1'):
            assert read(O / f'preflight_{a}.json')['passed'] and r['objective'] == p['arms'][a]
            trace = [json.loads(x) for x in (O / (r['tag'] + '_trace.jsonl')).read_text(encoding='utf8').splitlines()]
            assert len(trace) == 1024 and [x['samples'] for x in trace] == list(range(512, 524289, 512))
    vv = {(r['arm'], r['seed']): r for r in read(O / 'validation_results.json')['records']}
    assert len(vv) == 8
    ids = [r['match_id'] for r in vv['A', seeds[0]]['per_match']]
    for (a, z), r in vv.items():
        root, tag = location(a, z)
        assert r['weights_and_buffers_unchanged'] and sha(root / (tag + '_n524288.pth')) == r['checkpoint_sha256'] and ([x['match_id'] for x in r['per_match']] == ids)
    vm = {}
    for metric in ('action_accuracy', 'mse_half_A', 'cql', 'next_rank_ce', 'chosen_q_mean', 'chosen_q_rms'):
        arr = {a: np.array([[r[metric] for r in vv[a, z]['per_match']] for z in seeds]) for a in ARMS}
        vm[metric] = {'means': {a: float(x.mean()) for a, x in arr.items()}, 'contrasts': {f'{a}_minus_A': interval(arr[a] - arr['A'], p['analysis']['validation_bootstrap_seed']) for a in ARMS[1:]}, 'interaction': interval(arr['H1'] - arr['H'] - (arr['M1'] - arr['A']), p['analysis']['validation_bootstrap_seed'])}
    old = read(AB / 'arena_results.json')
    oldh = read(H / 'arena_exploration.json')
    new = read(O / 'arena_exploration.json')
    assert new['completed'] and new['opponent_sha256'] == oldh['opponent_sha256'] == old['opponent_sha256'] and (new['source_sha256'] == sha(O / 'evaluate_balance.py')) and (new['protocol_sha256'] == sha(O / 'protocol.json'))
    rows = [r for r in old['records'] if r['arm'] == 'A'] + oldh['records'] + new['records']
    ap = p['arena_plan']
    arr = game_arrays(rows, ARMS, seeds, range(ap['exploration_deal_start'], ap['exploration_deal_start'] + 32))
    rs = p['analysis']['exploration_bootstrap_seed']
    exploratory = {f'{a}_minus_A': interval(arr[a] - arr['A'], rs) for a in ARMS[1:]}
    exploratory.update(M1_minus_A=interval(arr['M1'] - arr['A'], rs), H1_minus_H=interval(arr['H1'] - arr['H'], rs), interaction=interval(arr['H1'] - arr['H'] - (arr['M1'] - arr['A']), rs))
    eligibility = {a: {'accuracy_guard': vm['action_accuracy']['means'][a] - vm['action_accuracy']['means']['A'] >= -0.01, 'both_seeds_positive': all((x > 0 for x in exploratory[f'{a}_minus_A']['per_seed']))} for a in ('M1', 'H1')}
    candidates = [a for a in ('M1', 'H1') if all(eligibility[a].values())]
    selected = max(candidates, key=lambda a: exploratory[f'{a}_minus_A']['mean']) if candidates else None
    decision = {'run_fresh_confirmation': bool(selected), 'selected_arm': selected, 'eligibility': eligibility, 'protocol_sha256': sha(O / 'protocol.json'), 'selection_rule': 'eligible highest pooled points; exact tie M1', 'interpretation': 'Viewed exploratory deals; not independent confirmation'}
    if (O / 'screen_decision.json').exists():
        assert read(O / 'screen_decision.json') == decision
    else:
        save('screen_decision.json', decision)
    save('validation_comparisons.json', vm)
    save('exploratory_comparisons.json', exploratory)
    table = []
    for a in ARMS:
        games = [r for r in rows if r['arm'] == a]
        ranks = np.array([r['rank'] for r in games])
        v = {m: vm[m]['means'][a] for m in vm}
        table.append({'arm': a, 'regression': p['arms'][a]['regression'], 'cql_weight': p['arms'][a]['cql_weight'], 'training_minutes': float(np.mean([tr[a, z]['training_seconds'] for z in seeds]) / 60), 'accuracy_percent': 100 * v['action_accuracy'], 'common_half_mse': v['mse_half_A'], 'cql': v['cql'], 'aux_ce': v['next_rank_ce'], 'mean_rank': float(ranks.mean()), 'mean_points': float(arr[a].mean()), 'first_percent': float((ranks == 1).mean() * 100), 'last_percent': float((ranks == 4).mean() * 100), 'exploratory_games': len(games)})
    curves = [{'arm': a, 'seed': z, 'samples': r['samples'], 'training_seconds': r['training_seconds'], 'accuracy': r['mean']['action_accuracy'], 'mse_half': r['mean']['mse_half'], 'cql': r['mean']['cql'], 'aux_ce': r['mean']['next_rank_ce']} for (a, z), t in tr.items() for r in t['validation']]
    for n, data in [('comparison.csv', table), ('learning_curves.csv', curves)]:
        with (O / n).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    save('screen_results.json', {'table': table, 'exploratory': exploratory, 'decision': decision})
    if not final:
        print(json.dumps(decision))
        return
    fresh = None
    benefit = False
    if selected:
        fr = read(O / 'arena_fresh.json')
        assert fr['completed'] and fr['opponent_sha256'] == old['opponent_sha256'] and (fr['source_sha256'] == sha(O / 'evaluate_balance.py')) and (fr['protocol_sha256'] == sha(O / 'protocol.json'))
        ar = game_arrays(fr['records'], ('A', selected), seeds, range(ap['fresh_deal_start'], ap['fresh_deal_start'] + 32))
        assert not {r['deal'] for r in rows} & {r['deal'] for r in fr['records']}
        fresh = interval(ar[selected] - ar['A'], p['analysis']['fresh_bootstrap_seed'])
        benefit = bool(fresh['paired_cluster_95ci'][0] > 0 and all((x > 0 for x in fresh['per_seed'])))
    else:
        assert not (O / 'arena_fresh.json').exists()
    result = {'completed': True, 'table': table, 'exploratory': exploratory, 'screen': decision, 'fresh_candidate_minus_A': fresh, 'clear_benefit_gate_passed': benefit, 'new_training_runs': 4, 'reused_training_runs': 4, 'new_exploratory_games': 512, 'cached_exploratory_games': 512, 'new_fresh_games': 512 if selected else 0, 'no_data_expansion': True, 'limits': 'Exploratory factorial interaction on viewed deals,2 fixed training seeds,32deal clusters,one opponent,~one data pass; reused development validation; no population-seed or converged-performance claim.'}
    save('analysis.json', result)
    save('final_audit.json', {'passed': True, 'paired_config_initialization_labels_sample_order': True, 'frozen_sources_verified': True, 'new_raw_games_verified': 512 + (512 if selected else 0), 'cached_raw_games_verified': 512, 'sealed_test_unused': True, 'gradient_diagnostic_passed': read(O / 'gradient_diagnostic.json')['passed']})
    print(json.dumps(result, indent=2))
if __name__ == '__main__':
    main(len(sys.argv) > 1 and sys.argv[1] == 'final')
