"""Summaries include complete paired cells only. Each deal, not game, is resampled."""
from project import read_json
import csv
import hashlib
import json
import os
import pathlib
import sys
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'final/runs'
import numpy as np
sys.path.insert(0, str(ROOT / 'milestone/offline_experiments_20261113'))
from process_support import atomic

def read(path):
    return read_json(path)

def table(name, rows):
    if not rows:
        return
    p = OUT / name
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)

def main():
    plan = read(OUT / 'small/plan.json')
    seeds = plan['seeds']
    arena = plan['arena']
    deals = np.arange(arena['deal_start'], arena['deal_start'] + arena['deals'])
    expected = [(int(d), seat) for d in deals for seat in range(4)]
    cells = {}
    rows = []
    for cohort in ('small', 'expanded', 'history_ordered', 'history_shuffled', 'history_bag'):
        for dest in sorted((OUT / cohort / 'arena').glob('*/results.json')):
            result = read(dest)
            job = result['job']
            assert result['passed']
            records = sorted(result['records'], key=lambda r: (r['deal'], r['seat']))
            assert [(r['deal'], r['seat']) for r in records] == expected
            pts = np.array([r['points'] for r in records])
            ranks = np.array([r['rank'] for r in records])
            assert np.array_equal(pts, np.array([3, 1.5, 0, -4.5])[ranks - 1])
            matrix = np.stack([pts, ranks == 1, ranks == 4], axis=-1).reshape(len(deals), 4, 3).mean(axis=1)
            spec = (cohort, job['arm'], job['budget'], job['goal'])
            cells.setdefault(spec, {})[job['seed']] = matrix
            val = OUT / cohort / 'runs' / f"{job['arm']}_b{job['budget']}_s{job['seed']}" / 'validation.json'
            goal = ('standard', 'first', 'avoid_last')[job['goal']]
            acc = read(val)['by_goal'][goal]['action_accuracy'] if val.exists() else None
            rows.append(dict(cohort=cohort, arm=job['arm'], budget=job['budget'], goal=goal, seed=job['seed'], deals=len(deals), games=len(pts), points=float(pts.mean()), first_rate=float((ranks == 1).mean()), last_rate=float((ranks == 4).mean()), development_action_accuracy=acc, checkpoint_sha256=result['identity']['checkpoint_sha256'], opponent_sha256=result['identity']['opponent_sha256']))
    table('arena_by_seed.csv', rows)
    assert len({r['opponent_sha256'] for r in rows}) <= 1
    contrasts = []

    def compare(label, lhs, rhs, metric=0, primary=False):
        if any((set(cells.get(k, {})) != set(seeds) for k in (lhs, rhs))):
            return
        ds = np.array([cells[lhs][s][:, metric] - cells[rhs][s][:, metric] for s in seeds])
        means = ds.mean(axis=0)
        boot = means[resamples].mean(axis=1)
        bounds = (0.0125, 0.9875) if primary else (0.025, 0.975)
        low, high = np.quantile(boot, bounds)
        contrasts.append(dict(contrast=label, metric=('points', 'first_rate', 'last_rate')[metric], difference=float(means.mean()), ci_level=1 - 2 * bounds[0], lower=float(low), upper=float(high), paired_deals=len(deals), training_seeds=len(seeds), seed_1=float(ds[0].mean()), seed_2=float(ds[1].mean()), seed_3=float(ds[2].mean()), primary=primary))
    resamples = np.random.default_rng(2026112103).integers(len(deals), size=(20000, len(deals)))
    for arm in ('W', 'C'):
        for metric in range(3):
            compare(f'expanded {arm}-A at b4', ('expanded', arm, 4, 0), ('expanded', 'A', 4, 0), metric, metric == 0)
        for arm2 in ('PW',) if arm == 'W' else ('P',):
            compare(f'expanded {arm}-{arm2} at b4', ('expanded', arm, 4, 0), ('expanded', arm2, 4, 0))
        for g in (1, 2):
            compare(f'expanded {arm}, goal {g} vs standard', ('expanded', arm, 4, g), ('expanded', arm, 4, 0), g)
    for arm in ('A', 'C', 'W'):
        for eb, sb, description in ((4, 4, 'equal examples'), (4, 1, 'about one pass'), (16, 4, 'about four passes')):
            compare(f'{arm} expanded b{eb}-small b{sb}, {description}', ('expanded', arm, eb, 0), ('small', arm, sb, 0))
    for control in ('small', 'history_shuffled', 'history_bag'):
        compare('ordered history vs ' + control, ('history_ordered', 'A', 4, 0), (control, 'A', 4, 0))
    table('paired_contrasts.csv', contrasts)
    atomic(OUT / 'summary_status.json', {'complete_seed_policy_cells': len(rows), 'complete_contrasts': len(contrasts), 'complete_primary_contrasts': sum((r['primary'] for r in contrasts)), 'only_complete_three_seed_contrasts': True})
if __name__ == '__main__':
    main()
