"""Fit adjacent-rank rewards using decision frequencies in the frozen training set."""
import os
import numpy as np
from specialists import BASE, ROOT as CONTROL, digest, freeze
from followthrough import OUT, atomic, read
ROOT = OUT / 'adjacent_rank'
FRACTION = 0.25
MIN_RELATIVE_RMS = 0.05

def adjacent(labels, scales):
    standard, first, minus_last = (labels / scales).T
    second = (standard - 3 * first - 4.5 * minus_last) / 1.5
    third = minus_last - first - second
    return np.stack((first + FRACTION * second, minus_last - FRACTION * third), axis=0).T

def prepare():
    dataset = read(BASE / 'dataset.json')
    plan = read(CONTROL / 'plan.json')
    scales = np.array(plan['label_scales'])
    for name in ('dataset.json', 'rewards.npz'):
        assert digest(BASE / name) == read(OUT / 'data_ready.json')['datasets'][str(BASE / name)]
    freeze(ROOT / 'dataset.json', dataset)
    with np.load(BASE / 'rewards.npz', allow_pickle=False) as bank:
        labels = {mid: bank[mid] for mid in bank.files}
    new = {mid: adjacent(x, scales) for mid, x in labels.items()}
    old_rows, new_rows, counts, close = ([], [], [], [])
    for row in dataset['train']:
        mid = row['match_id']
        with np.load(row['label_file'], allow_pickle=False) as z:
            features = z['p0_grp_feature']
            scores = np.rint(features[:, 3:] * 10000)
            for p in range(4):
                kyoku = z[f'p{p}_at_kyoku'].astype(int)
                n = len(features)
                mask = z[f'p{p}_masks'].sum(axis=1) > 1
                other = np.delete(scores, p, axis=1)
                late = features[:, 0] >= 6
                near = np.column_stack([abs(scores[:, p] - op) <= 8000 for op in (other.max(axis=1), other.min(axis=1))])
                close.extend(np.bincount(kyoku[mask], minlength=n)[:, None] * late[:, None] * near)
                counts.extend(np.bincount(kyoku, minlength=n))
                old_rows.extend(labels[mid][:, p, 1:])
                new_rows.extend(new[mid][:, p, :])
    old, raw, w, close = map(np.asarray, (old_rows, new_rows, counts, close))
    assert w.sum() == sum((row['audit_rows'] for row in dataset['train']))

    def std(x):
        return np.sqrt(np.average((x - np.average(x, axis=0, weights=w)) ** 2, axis=0, weights=w))
    reference_std = std(old)
    factors = reference_std / std(raw)
    calibrated = raw * factors
    assert np.allclose(std(calibrated), reference_std)
    rms = np.sqrt(np.sum(close * (calibrated - old) ** 2, axis=0) / close.sum(axis=0))
    ratio = rms / reference_std
    assert np.isfinite(ratio).all() and np.all(close.sum(axis=0) > 0)
    for mid, x in labels.items():
        x[:, :, 1:] = new[mid] * factors
    tmp = ROOT / 'rewards.pending.npz'
    np.savez_compressed(tmp, **labels)
    os.replace(tmp, ROOT / 'rewards.npz')
    report = dict(training_matches=len(dataset['train']), decision_rows=int(w.sum()), fraction=FRACTION, min_relative_rms=MIN_RELATIVE_RMS, goals=['F', 'L'], close_decisions=close.sum(axis=0).tolist(), std_reference=reference_std.tolist(), std_new=std(calibrated).tolist(), label_scales=factors.tolist(), relative_rms=ratio.tolist(), eligible=(ratio >= MIN_RELATIVE_RMS).tolist(), rewards_sha256=digest(ROOT / 'rewards.npz'))
    freeze(ROOT / 'diagnostic.json', report)
    return report
