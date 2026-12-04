"""Resumable adjacent-rank specialists and matched original specialists on fresh deals."""
import json
import os
import subprocess
import sys
import time
import traceback
from followthrough import HERE, OUT, atomic, busy, lock, read
from specialists import GOALS, ROOT as CONTROL, digest, freeze
from goal_followup import interval, records
ROOT = OUT / 'adjacent_rank'
MARKER = ROOT / 'complete.json'

def setup():
    from adjacent_labels import prepare
    gatefile = ROOT / 'diagnostic.json'
    gate = read(gatefile) if gatefile.exists() else prepare()
    assert digest(ROOT / 'rewards.npz') == gate['rewards_sha256']
    assert read(ROOT / 'dataset.json') == read(CONTROL / 'dataset.json')
    plan = read(CONTROL / 'plan.json')
    plan['arena'] = dict(deal_start=202652801, key=2026112701, deals=64)
    plan['label_scales'] = [1.0, *gate['label_scales']]
    plan['primary'] = 'F first-rate and L fourth-rate versus the original specialist on identical fresh deals.'
    plan['acceptance'] = 'Exploratory paired 95% deal intervals, all four rank rates and seed-specific differences.'
    plan.pop('specialist_scope', None)
    plan['diagnostic_sha256'] = digest(gatefile)
    jobs = []
    for (arm, goal), ok in zip(GOALS.items(), gate['eligible'], strict=True):
        plan['arms']['old' + arm] = plan['arms'][arm]
        if ok:
            for seed in plan['seeds']:
                for kind, budget, model in [('train', 1, arm), ('train', 2, arm), ('train', 4, arm), ('validate', 4, arm), ('arena', 4, arm), ('arena', 4, 'old' + arm)]:
                    jobs.append(dict(cohort=ROOT.name, kind=kind, arm=model, budget=budget, goal=goal, seed=seed, id=f'{kind}_{model}{goal}_b{budget}_s{seed}'))
    sources = read(CONTROL / 'execution_sources.json')
    for name in ('adjacent_labels.py', 'adjacent_queue.py'):
        sources['local'][name] = digest(HERE / name)
    freeze(ROOT / 'plan.json', plan)
    freeze(ROOT / 'execution_sources.json', sources)
    freeze(ROOT / 'jobs.json', jobs)
    return jobs

def worker(job):
    from env import O
    from worker_final import run
    import paths
    assert O == ROOT and job in read(ROOT / 'jobs.json')
    if job['arm'].startswith('old'):
        assert job['kind'] == 'arena'

        def control_paths(arm, budget, seed):
            assert (arm, budget, seed) == (job['arm'], 4, job['seed'])
            folder = CONTROL / 'runs' / f'{arm[3:]}_b4_s{seed}'
            return (folder / 'final.pth', folder / 'results.json')
        paths.checkpoint_paths = control_paths
    while busy(OUT / 'gpu.lock'):
        time.sleep(5)
    with lock(OUT / 'gpu.lock'):
        return run(job)

def verify(jobs):
    import gzip
    from env import audit, PTS
    from queue_runtime import completed
    assert all((completed(j) for j in jobs))
    results = {}
    games = 0
    for arm, goal in GOALS.items():
        for seed in read(ROOT / 'plan.json')['seeds']:
            if not any((j['arm'] == arm and j['seed'] == seed for j in jobs)):
                continue
            cells = []
            reports = []
            for root, model in ((ROOT, arm), (CONTROL, 'old' + arm)):
                ident, rows = records(ROOT.name, model, 4, seed, goal)
                training = read(root / 'runs' / f'{arm}_b4_s{seed}' / 'results.json')
                assert ident['checkpoint_sha256'] == training['checkpoint_sha256']
                assert training['samples'] == 2097152 and training['policy_games'] == 3200
                reports.append(training)
                for (deal, seat), r in rows.items():
                    from pathlib import Path
                    path = Path(r['log_path'])
                    assert digest(path) == r['sha256']
                    with gzip.open(path, 'rt', encoding='utf8') as stream:
                        events = [json.loads(line) for line in stream]
                    assert events[0]['seed'] == [deal, 2026112701] and events[0]['names'][seat] == 'challenger'
                    assert events[-1]['type'] == 'end_game'
                    events[0]['names'] = [f'seat_{i}' for i in range(4)]
                    ledger = audit.inspect_scores(events)
                    assert ledger['final_scores'] == r['final_scores'] and ledger['rank_by_player'][seat] + 1 == r['rank']
                    assert PTS[r['rank'] - 1] == r['points']
                    games += 1
                cells.append((ident, rows))
            assert reports[0]['chain'] == reports[1]['chain']
            assert cells[0][0]['opponent_sha256'] == cells[1][0]['opponent_sha256']
            a, b = (cells[0][1], cells[1][1])
            assert a.keys() == b.keys() and len(a) == 256
            entry = results.setdefault(arm, dict(seeds=[], rates=[], differences=[[] for _ in range(4)]))
            entry['seeds'].append(seed)
            entry['rates'].append([[sum((v['rank'] == rank for v in cell.values())) / 256 for rank in range(1, 5)] for cell in (a, b)])
            for rank, diffs in enumerate(entry['differences'], 1):
                diffs.append([sum((int(a[d, s]['rank'] == rank) - int(b[d, s]['rank'] == rank) for s in range(4))) / 4 for d in sorted({d for d, s in a})])
    for entry in results.values():
        entry['contrasts'] = [interval(d) for d in entry.pop('differences')]
    atomic(MARKER, dict(passed=True, jobs=len(jobs), verified_raw_games=games, results=results, queue_sha256=digest(ROOT / 'jobs.json'), diagnostic=read(ROOT / 'diagnostic.json')))

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'worker':
        sys.exit(worker(json.loads(sys.argv[2])))
    elif mode == 'verify':
        verify(read(ROOT / 'jobs.json'))
    elif mode == 'prepare':
        setup()
    else:
        raise ValueError('Expected prepare, worker, or verify.')
