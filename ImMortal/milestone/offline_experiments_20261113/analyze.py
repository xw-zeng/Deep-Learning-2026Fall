from queue_runtime import *
import csv

def paired(x):
    cluster = x.mean((0, 2))
    ix = np.random.default_rng(PLAN['bootstrap_seed']).integers(0, len(cluster), (PLAN['bootstrap_replicates'], len(cluster)))
    return {'mean': float(cluster.mean()), 'ci95': np.quantile(cluster[ix].mean(1), [0.025, 0.975]).tolist(), 'per_seed': x.reshape(2, -1).mean(1).tolist(), 'deal_clusters': len(cluster)}

def validation_result(arm, budget, seed):
    return read(O / 'runs' / f'{arm}_b{budget}_s{seed}' / 'validation.json')

def main(job):
    b = job['budget']
    fresh = bool(job.get('fresh'))
    dest = O / (f'analysis_fresh_b{b}.json' if fresh else f'analysis_b{b}.json')
    if fresh and (not read(O / 'analysis_b4.json')['fresh_gate']['passed']):
        atomic(dest, {'passed': True, 'skipped': True, 'reason': '4-unit gate failed; no fresh games added'})
        task_done(job, {'artifacts': {str(dest): sha(dest)}})
        return 0
    policies = ['A0', 'W0'] if fresh else ['A0', 'C0', 'C1', 'C2', 'W0', 'W1', 'W2', 'PW0']
    ap = PLAN['fresh'] if fresh else PLAN['arena']
    start = ap.get('start', ap.get('deal_start'))
    deals = list(range(start, start + ap['deals']))
    rows = []
    for policy in policies:
        arm = policy[:-1]
        g = int(policy[-1])
        for seed in PLAN['seeds']:
            jid = f"{('fresh' if fresh else 'arena')}_{policy}_b{b}_s{seed}"
            rr = read(O / 'arena' / jid / 'results.json')['records']
            assert len(rr) == len(deals) * 4
            rows.extend((dict(r, policy=policy, training_seed=seed) for r in rr))
    ix = {(r['policy'], r['training_seed'], r['deal'], r['seat']): r for r in rows}
    assert len(ix) == len(rows) == len(policies) * 2 * len(deals) * 4
    for r in rows:
        if 'log_path' in r:
            assert sha(r['log_path']) == r['sha256']
    vals = {metric: {pol: np.array([[[float(ix[pol, s, d, k]['points']) if metric == 'points' else float(ix[pol, s, d, k]['rank'] == 1) if metric == 'first' else float(ix[pol, s, d, k]['rank'] != 4) for k in range(4)] for d in deals] for s in PLAN['seeds']]) for pol in policies} for metric in ('points', 'first', 'avoid_last')}
    contrasts = [('W0', 'A0')] if fresh else [('W0', 'A0'), ('W0', 'C0'), ('W0', 'PW0'), ('W1', 'C1'), ('W2', 'C2'), ('W2', 'A0'), ('W2', 'PW0'), ('W2', 'W0'), ('W1', 'W0')]
    effects = {f'{a}_minus_{z}': {m: paired(v[a] - v[z]) for m, v in vals.items()} for a, z in contrasts}
    table = []
    for pol in policies:
        arm = pol[:-1]
        g = int(pol[-1])
        acc = float(np.mean([validation_result(arm, b, s)['by_goal'][PLAN['goals'][g]]['action_accuracy'] for s in PLAN['seeds']]))
        table.append({'policy': pol, 'budget_units': b, 'samples_per_model': b * UNIT, 'action_accuracy': acc, 'mean_points': float(vals['points'][pol].mean()), 'first_rate': float(vals['first'][pol].mean()), 'last_rate': float(1 - vals['avoid_last'][pol].mean()), 'mean_rank': float(np.mean([r['rank'] for r in rows if r['policy'] == pol])), 'games': 2 * len(deals) * 4})
    tests = {}
    if not fresh:
        chains = []
        for arm in ('A', 'C', 'W', 'PW'):
            for seed in PLAN['seeds']:
                chains.append(read(O / 'runs' / f'{arm}_b{b}_s{seed}' / 'results.json')['chain'])
        assert len(set(chains)) == 1, 'Unequal presentation order in same-budget comparison'
        tests = {f'W0_above_{a}_both_seeds': all((v > 0 for v in effects[f'W0_minus_{a}']['points']['per_seed'])) for a in ('A0', 'C0', 'PW0')}
        tests.update(minimum_point_gain=effects['W0_minus_A0']['points']['mean'] >= 0.15, paired_ci_lower_positive=effects['W0_minus_A0']['points']['ci95'][0] > 0, accuracy_guard=next((r['action_accuracy'] for r in table if r['policy'] == 'W0')) >= next((r['action_accuracy'] for r in table if r['policy'] == 'A0')) - 0.01)
    result = {'passed': True, 'job': job, 'table': table, 'contrasts': effects, 'fresh_gate': {'passed': b == 4 and (not fresh) and all(tests.values()), 'tests': tests, 'eligible_only_at_budget': 4}, 'inference': 'One prespecified fresh comparison if4-unit gate passes; all other budgets and goal metrics are exploratory. Fixed2 training seeds; resample whole deal clusters, preserving seats/seeds.', 'source_sha256': sha(O / 'analyze.py'), 'plan_sha256': sha(O / 'plan.json')}
    atomic(dest, result)
    csvpath = O / (f'comparison_fresh_b{b}.csv' if fresh else f'comparison_b{b}.csv')
    tmp = csvpath.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    os.replace(tmp, csvpath)
    task_done(job, {'artifacts': {str(dest): sha(dest), str(csvpath): sha(csvpath)}})
    return 0
