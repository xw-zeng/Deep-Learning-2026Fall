"""Predeclare the secondary history study independently of final arena results."""
from env import *
import shutil

def main():
    audit_result = read(OUT / 'history_input_audit.json')
    assert audit_result['passed'] and audit_result['history_source'] == sha(HERE / 'history.py')
    base = read(OUT / 'small/plan.json')
    jobs = []
    for mode in ('ordered', 'shuffled', 'bag'):
        cohort = 'history_' + mode
        root = OUT / cohort
        root.mkdir(exist_ok=True)
        for n in ('dataset.json', 'rewards.npz', 'weight_stats.json'):
            dest = root / n
            if dest.exists():
                assert sha(dest) == sha(OUT / 'small' / n)
            else:
                shutil.copyfile(OUT / 'small' / n, dest)
        plan = {**base, 'history_mode': mode, 'history_population': '800 milestone training matches, same order and training recipe as small A. Latest 18 native public river slots separately for each opponent; final outcome and hidden draws absent.', 'history_contrasts': 'Exploratory ordered-shuffled, ordered-bag, and ordered-A standard points at four units. Same 64 previously fixed deals and three seeds, paired descriptive 95% intervals. No model selection or extra deals.', 'extra_parameters': audit_result['params'][mode]}
        if (root / 'plan.json').exists():
            assert read(root / 'plan.json') == plan
        else:
            atomic(root / 'plan.json', plan)
        sources = read(OUT / 'small/execution_sources.json')
        sources['local'].update({n: sha(HERE / n) for n in ('history.py', 'history_audit.py', 'history_plan.py')})
        if (root / 'execution_sources.json').exists():
            assert read(root / 'execution_sources.json') == sources
        else:
            atomic(root / 'execution_sources.json', sources)
    for seed in base['seeds']:
        for mode in ('ordered', 'shuffled', 'bag'):
            for kind, b in [('train', 1), ('train', 2), ('train', 4), ('validate', 4), ('arena', 4)]:
                jobs.append({'cohort': 'history_' + mode, 'kind': kind, 'arm': 'A', 'budget': b, 'seed': seed, 'goal': 0, 'id': f'{kind}_A0_b{b}_s{seed}'})
    dest = OUT / 'history_jobs.json'
    if dest.exists():
        assert read(dest) == jobs
    else:
        atomic(dest, jobs)
if __name__ == '__main__':
    main()
