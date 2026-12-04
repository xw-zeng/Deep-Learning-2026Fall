"""Freeze all comparisons and their evaluation budgets before viewing final games."""
import json
import pathlib
import sys
from env import ARCHIVE, LEGACY, OUT, HERE, atomic, read, sha
SEEDS = (202611124, 202611125, 202611126)
ARMS = ('A', 'C', 'W')

def main():
    original = read(LEGACY / 'configs/plan.json')
    plan = {k: original[k] for k in ('unit_samples', 'config', 'arms', 'continuation_peak_lr', 'label_scales', 'checkpoint_samples', 'checkpoint_seconds')}
    plan['arms']['P'] = {'goals': [0, 1, 2], 'conditioned': False, 'weight_beta': 0}
    plan.update(seeds=SEEDS, arena={'deal_start': 202632100, 'key': 2026112102, 'deals': 64}, primary='Expanded cohort at 2097152 presentations, standard mode. W-A and C-A; two paired 97.5% percentile intervals (Bonferroni family). Other contrasts descriptive 95%.', acceptance='Improvement supported for a primary contrast if adjusted lower bound exceeds zero. Report seed-specific effects irrespective of sign. Equal numbers of complete four-seat rotations required; no optional extra deals.', unit='524288 decision presentations, approximate passes reported using actual unique row counts.', paired_budget='Small b4 vs expanded b4 at fixed examples; small b1 vs expanded b4 at approximately one pass; small b4 vs expanded b16 at approximately four passes. Same stage schedule at equal-example comparisons. Equal-pass comparisons also differ in updates and LR stages.', data='800 existing, plus 200 random policy-training matches per month from the verified GRP training manifest. Fixed original training-only goal scales and weight normalization.', inference='FP32, frozen milestone original opponent, four seats per deal, 3 training seeds, bootstrap resamples whole deals jointly across methods and seeds. Seed uncertainty reported separately.', final_test='Logged test sealed during all development. Held-out simulator deals fixed once. Do not tune on final simulator outcomes.')
    jobs = []
    keys = set()

    def add(cohort, kind, arm, budget, seed, goal=0):
        name = f'{kind}_{arm}{goal}_b{budget}_s{seed}'
        key = (cohort, name)
        if key in keys:
            return
        keys.add(key)
        jobs.append(dict(cohort=cohort, kind=kind, arm=arm, budget=budget, seed=seed, goal=goal, id=name))

    def fit(cohort, arm, budget, seed):
        for b in (1, 2, 4, 8, 16):
            if b <= budget:
                add(cohort, 'train', arm, b, seed)

    def cell(cohort, arm, budget, seed, goals=(0,)):
        fit(cohort, arm, budget, seed)
        add(cohort, 'validate', arm, budget, seed)
        for g in goals:
            add(cohort, 'arena', arm, budget, seed, g)
    for s in SEEDS[:2]:
        for arm in ARMS:
            cell('small', arm, 4, s)
    for s in SEEDS:
        for arm in ARMS:
            cell('expanded', arm, 4, s)
    for s in SEEDS:
        for arm in ARMS:
            cell('small', arm, 4, s)
            cell('small', arm, 1, s)
        for arm in ('P', 'PW'):
            cell('expanded', arm, 4, s)
        for arm in ('C', 'W'):
            cell('expanded', arm, 4, s, (1, 2))
    for s in SEEDS:
        for arm in ARMS:
            cell('expanded', arm, 16, s)
    for cohort in ('small', 'expanded'):
        dest = OUT / cohort / 'plan.json'
        if dest.exists():
            assert read(dest) == json.loads(json.dumps(plan))
        else:
            atomic(dest, plan)
    if (OUT / 'jobs.json').exists():
        assert read(OUT / 'jobs.json') == jobs
    else:
        atomic(OUT / 'jobs.json', jobs)
    files = ['env.py', 'paths.py', 'train.py', 'objectives.py', 'queue_runtime.py', 'evaluate.py', 'prepare.py', 'protocol.py']
    external = [LEGACY / x for x in ('architectures.py', 'base_architectures.py', 'experiment.py', 'data.py', 'process_support.py')]
    for root in ('proposal/foundation/immortal_data', 'proposal/foundation/immortal_train'):
        external.extend(sorted((ARCHIVE.parent / root).glob('*.py')))
    for cohort in ('small', 'expanded'):
        source = {'local': {n: sha(HERE / n) for n in files}, 'external': {str(p): sha(p) for p in external}}
        dest = OUT / cohort / 'execution_sources.json'
        if dest.exists():
            assert read(dest) == source
        else:
            atomic(dest, source)
if __name__ == '__main__':
    main()
