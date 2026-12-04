"""Recompute paired contrasts from the included game outcomes."""

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (202611124, 202611125, 202611126)
POINTS = (3, 1.5, 0, -4.5)


def load_cells(path):
    cells = defaultdict(dict)
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['cohort'], row['arm'], int(row['budget']), int(row['goal']))
            pair = (int(row['seed']), int(row['deal']), int(row['seat']))
            rank = int(row['rank'])
            assert rank in range(1, 5) and pair[2] in range(4)
            assert float(row['points']) == POINTS[rank - 1]
            assert pair not in cells[key], (key, pair)
            cells[key][pair] = rank
    for key, ranks in cells.items():
        deals = sorted({p[1] for p in ranks})
        assert len(deals) == (32 if key[0] == 'fresh_c_modes' else 64)
        assert set(ranks) == {(s, d, seat) for s in SEEDS for d in deals for seat in range(4)}
    return cells


def matrix(cells, key, metric='points'):
    rows = cells[key]
    deals = sorted({p[1] for p in rows})

    def value(rank):
        return POINTS[rank - 1] if metric == 'points' else float(rank == (1 if metric == 'first_rate' else 4))

    return np.array([[statistics.mean(value(rows[s, d, seat]) for seat in range(4))
                      for d in deals] for s in SEEDS])


def interval(delta, level=.95, followup=False):
    means = delta.mean(axis=0)
    if followup:
        rng = random.Random(2026112607)
        samples = sorted(statistics.mean(rng.choices(means.tolist(), k=len(means))) for _ in range(10000))
        bounds = [samples[250], samples[-251]]
    else:
        indices = np.random.default_rng(2026112103).integers(len(means), size=(20000, len(means)))
        bounds = np.quantile(means[indices].mean(axis=1), [(1 - level) / 2, 1 - (1 - level) / 2]).tolist()
    return {'mean': float(delta.mean()), 'seeds': delta.mean(axis=1).tolist(), 'ci': bounds, 'level': level}


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def reproduce():
    cells = load_cells(HERE / 'evidence/games.csv')
    expected = json.loads((HERE / 'evidence/expected.json').read_text())
    contrasts = {}

    def compare(name, lhs, rhs, level=.95, followup=False):
        assert cells[lhs].keys() == cells[rhs].keys()
        contrasts[name] = interval(matrix(cells, lhs) - matrix(cells, rhs), level, followup)

    for arm in ('C', 'W'):
        compare(arm + '-A_primary', ('expanded', arm, 4, 0), ('expanded', 'A', 4, 0), .975)
        compare(arm + '-A_four', ('expanded', arm, 16, 0), ('expanded', 'A', 16, 0), followup=True)
        compare(arm + '-constant', ('expanded', arm, 4, 0), ('expanded', 'P' if arm == 'C' else 'PW', 4, 0))
        change = (matrix(cells, ('expanded', arm, 16, 0)) - matrix(cells, ('expanded', 'A', 16, 0))
                  - matrix(cells, ('expanded', arm, 4, 0)) + matrix(cells, ('expanded', 'A', 4, 0)))
        contrasts[arm + '_change_in_advantage'] = interval(change, followup=True)
    for arm in ('A', 'C', 'W'):
        for eb, sb, label in ((4, 4, 'equal_samples'), (4, 1, 'one_pass'), (16, 4, 'four_passes')):
            compare(arm + '_' + label, ('expanded', arm, eb, 0), ('small', arm, sb, 0))
    for name, saved in expected['contrasts'].items():
        close(contrasts[name]['mean'], saved['mean'])
        close(contrasts[name]['ci'], saved['ci'])
        if 'seeds' in saved:
            close(contrasts[name]['seeds'], saved['seeds'])

    history = {}
    with (HERE / 'evidence/paired_contrasts.csv').open(newline='') as stream:
        saved_rows = list(csv.DictReader(stream))
    for control in ('small', 'history_shuffled', 'history_bag'):
        lhs, rhs = ('history_ordered', 'A', 4, 0), (control, 'A', 4, 0)
        assert cells[lhs].keys() == cells[rhs].keys()
        for metric in ('points',):
            result = interval(matrix(cells, lhs, metric) - matrix(cells, rhs, metric))
            saved = next(r for r in saved_rows if r['contrast'] == 'ordered history vs ' + control and r['metric'] == metric)
            close([result['mean'], *result['ci']], [float(saved[k]) for k in ('difference', 'lower', 'upper')])
            history[control + ':' + metric] = result

    absolute = []
    for row in expected['absolute']:
        cohort = 'small' if row['matches'] == 800 else 'expanded'
        key = (cohort, row['arm'], int(row['passes'] * (1 if cohort == 'small' else 4)), 0)
        result = {'matches': row['matches'], 'passes': row['passes'], 'arm': row['arm']}
        for output, metric, scale in (('points', 'points', 1), ('first', 'first_rate', 100), ('fourth', 'last_rate', 100)):
            result[output] = float(matrix(cells, key, metric).mean() * scale)
            close(result[output], row[output])
        absolute.append(result)

    fresh = {}
    baseline = cells['fresh_c_modes', 'C', 16, 0]
    for goal, rank in ((1, 1), (2, 4)):
        mode = cells['fresh_c_modes', 'C', 16, goal]
        assert baseline.keys() == mode.keys()
        pairs = [(baseline[k], mode[k]) for k in baseline]
        fresh[str(goal)] = dict(base_count=sum(b == rank for b, m in pairs),
                               mode_count=sum(m == rank for b, m in pairs),
                               gained_rank=sum(m == rank and b != rank for b, m in pairs),
                               lost_rank=sum(b == rank and m != rank for b, m in pairs),
                               changed_finishes=sum(b != m for b, m in pairs), games_per_mode=len(pairs))
    assert fresh == expected['fresh_mode_counts']
    records = sum(map(len, cells.values()))
    assert records == 17280
    return dict(passed=True, game_records=records, contrasts=contrasts, history=history,
                absolute=absolute, fresh_mode_counts=fresh)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = reproduce()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f"Verified {result['game_records']:,} outcomes, {len(result['contrasts'])} contrasts, 3 history contrasts, and fresh-mode counts.")
