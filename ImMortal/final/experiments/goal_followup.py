"""Continue development diagnostics as frozen queue outputs arrive."""
import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
import traceback
from followthrough import HERE, OUT, atomic, busy, lock, read
DEST = OUT / 'goal_switch_diagnostic'
SEEDS = (202611124, 202611125, 202611126)
PILOT_SEED = SEEDS[-1]

def run_script(name, *args):
    with (DEST / 'followup.log').open('ab') as log:
        subprocess.run([sys.executable, '-B', '-u', str(HERE / (name + '.py')), *args], cwd=HERE, stdout=log, stderr=subprocess.STDOUT, check=True)

def diagnostic(cohort, arm, seed):
    folder = f'{arm}_{seed}' if cohort == 'expanded' else f'{cohort}_{arm}_{seed}'
    dest = DEST / folder
    val = OUT / cohort / 'runs' / f'{arm}_b4_s{seed}' / 'validation.json'
    if not val.exists() or busy(dest / 'run.lock'):
        return None
    path = dest / 'summary.json'
    summary = read(path) if path.exists() else {}
    digest = hashlib.sha256((HERE / 'goal_switch_diagnostic.py').read_bytes()).hexdigest()
    if summary.get('identity', {}).get('analysis') != digest or summary.get('cohort') != cohort:
        run_script('goal_switch_diagnostic', '--cohort', cohort, '--arm', arm, '--seed', str(seed))
        summary = read(path)
    assert summary['matches'] == 50 and summary['identity']['checkpoint'] == read(val)['checkpoint_sha256']
    return summary['groups']['late_near_either']

def records(cohort, arm, budget, seed, goal):
    tag = f'arena_{arm}{goal}_b{budget}_s{seed}'
    base = OUT / cohort
    if not (base / 'completed' / (tag + '.json')).exists():
        return None
    data = read(base / 'arena' / tag / 'results.json')
    ap = read(base / 'plan.json')['arena']
    expected = {(d, s) for d in range(ap['deal_start'], ap['deal_start'] + ap['deals']) for s in range(4)}
    rows = {(r['deal'], r['seat']): r for r in data['records']}
    assert data['passed'] and data['job']['id'] == tag and (len(data['records']) == len(rows)) and (rows.keys() == expected)
    return (data['identity'], rows)

def paired(lhs, rhs, metric):
    left, a = lhs
    right, b = rhs
    assert left['opponent_sha256'] == right['opponent_sha256'] and a.keys() == b.keys()
    if left['job']['arm'] == right['job']['arm'] and left['job']['budget'] == right['job']['budget']:
        assert left['checkpoint_sha256'] == right['checkpoint_sha256']

    def measure(r):
        if metric == 'points':
            return r['points']
        return float(r['rank'] == (1 if metric == 'first' else 4))
    return [sum((measure(a[d, s]) - measure(b[d, s]) for s in range(4))) / 4 for d in sorted({d for d, s in a})]

def interval(by_seed, level=0.95):
    means = [statistics.mean(vals) for vals in zip(*by_seed)]
    rng = random.Random(2026112607)
    boots = sorted((statistics.mean(rng.choices(means, k=len(means))) for _ in range(10000)))
    tail = round(len(boots) * (1 - level) / 2)
    return dict(mean=statistics.mean(means), seed_differences=[statistics.mean(v) for v in by_seed], deal_bootstrap_interval=[boots[tail], boots[-tail - 1]], level=level, deals=len(means))

def budget_comparison():
    comparisons = {}
    for arm in ('C', 'W'):
        by_budget = {}
        for budget in (4, 16):
            differences = []
            for seed in SEEDS:
                a = records('expanded', 'A', budget, seed, 0)
                model = records('expanded', arm, budget, seed, 0)
                if a and model:
                    differences.append(paired(model, a, 'points'))
            if len(differences) == len(SEEDS):
                by_budget[budget] = differences
        if len(by_budget) == 2:
            contrasts = [[x - y for x, y in zip(high, low)] for high, low in zip(by_budget[16], by_budget[4])]
            comparisons[arm] = dict(one_pass=interval(by_budget[4]), four_passes=interval(by_budget[16]), change_in_advantage=interval(contrasts))
    return comparisons

def pilot_job(kind, arm, budget, goal=0):
    tag = f'{kind}_{arm}{goal}_b{budget}_s{PILOT_SEED}'
    job = dict(id=tag, kind=kind, arm=arm, budget=budget, goal=goal, seed=PILOT_SEED, cohort='separate_heads')
    run_script('head_pilot', json.dumps(job))

def pilot():
    run_script('head_pilot', 'prepare')
    root = OUT / 'separate_heads' / 'runs' / f'H_b4_s{PILOT_SEED}'
    for budget in (1, 2, 4):
        pilot_job('train', 'H', budget)
    candidate = read(root / 'results.json')
    reference = read(OUT / 'small' / 'runs' / f'A_b4_s{PILOT_SEED}' / 'results.json')
    control = read(OUT / 'small' / 'runs' / f'C_b4_s{PILOT_SEED}' / 'results.json')
    assert candidate['chain'] == reference['chain'] == control['chain']
    assert candidate['samples'] == reference['samples'] == control['samples'] == 2097152
    for key in ('mortal', 'current_dqn', 'aux_net'):
        assert candidate['final_digests'][key] == reference['final_digests'][key], 'Protected standard policy diverged: ' + key
    pilot_job('validate', 'H', 4)
    high = diagnostic('separate_heads', 'H', PILOT_SEED)
    original = diagnostic('small', 'C', PILOT_SEED)
    assert high['decisions'] == original['decisions']
    passed = high['percent'] >= 1 and high['percent'] > original['percent'] and (high['affected_matches'] >= 5)
    result = dict(H=high, C=original, standard_A_digests_match=True, sample_order_matches=True, development_gate=passed)
    atomic(DEST / 'pilot_development.json', result)
    if not passed:
        return dict(result, expansion_supported=False)
    effects = {}
    for arm in ('H', 'C'):
        for g in (0, 1, 2):
            pilot_job('arena', arm, 4, g)
        data = [records('separate_heads', arm, 4, PILOT_SEED, g) for g in (0, 1, 2)]
        effects[arm] = dict(first=interval([paired(data[1], data[0], 'first')]), last=interval([paired(data[2], data[0], 'last')]))
    h, c = (effects['H'], effects['C'])
    passed = h['first']['mean'] > 0 and h['last']['mean'] < 0 and (h['first']['mean'] >= c['first']['mean']) and (h['last']['mean'] <= c['last']['mean'])
    return dict(result, fresh_paired_effects=effects, expansion_supported=passed, interpretation='One training seed and 32 fresh deals. Expansion eligibility is exploratory.')

def advance(before_history=False):
    if (DEST / 'complete.json').exists():
        return True
    groups, modes = ({}, {})
    for arm in ('C', 'W'):
        groups[arm], modes[arm] = ({}, {})
        for seed in SEEDS:
            g = diagnostic('expanded', arm, seed)
            if g is not None:
                groups[arm][str(seed)] = g
            data = [records('expanded', arm, 4, seed, goal) for goal in (0, 1, 2)]
            if all(data):
                modes[arm][str(seed)] = dict(first=statistics.mean(paired(data[1], data[0], 'first')), last=statistics.mean(paired(data[2], data[0], 'last')))
    atomic(DEST / 'status.json', dict(stage='collecting', late_close=groups, paired_mode_differences=modes))
    if any((len(d[arm]) != len(SEEDS) for d in (groups, modes) for arm in ('C', 'W'))):
        return False
    weak = all((sum((v['percent'] < 1 for v in groups[a].values())) >= 2 for a in groups))
    directional = any((sum((v['first'] > 0 and v['last'] < 0 for v in modes[a].values())) >= 2 and statistics.mean((v['first'] for v in modes[a].values())) > 0 and (statistics.mean((v['last'] for v in modes[a].values())) < 0) for a in modes))
    decision = dict(weak_switching=weak, replicated_directional_effect=directional, run_pilot=weak and (not directional))
    atomic(DEST / 'decision.json', decision)
    if before_history:
        assert read(OUT / 'status.json')['state'] == 'core_complete'
    elif read(OUT / 'monitor.json')['state'] != 'complete':
        return False
    budget = budget_comparison()
    assert set(budget) == {'C', 'W'}
    atomic(DEST / 'training_budget_comparison.json', budget)
    with lock(DEST / 'pilot.lock'):
        if decision['run_pilot']:
            atomic(DEST / 'status.json', dict(stage='running_pilot', late_close=groups, paired_mode_differences=modes))
        result = pilot() if decision['run_pilot'] else None
        atomic(DEST / 'complete.json', dict(decision=decision, pilot=result, training_budget_comparison=budget))
        atomic(DEST / 'status.json', dict(stage='complete', late_close=groups, paired_mode_differences=modes))
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run one diagnostic/follow-up step.')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--before-history', action='store_true')
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    try:
        if args.before_history:
            advance(before_history=True)
        else:
            with lock(DEST / 'observer.lock'):
                if not busy(DEST / 'boundary.lock'):
                    advance()
    except Exception:
        atomic(DEST / 'failure.json', dict(unix=time.time(), error=traceback.format_exc()))
        raise
