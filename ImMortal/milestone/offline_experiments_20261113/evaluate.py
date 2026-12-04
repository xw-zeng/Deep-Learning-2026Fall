from project import weight_path
from queue_runtime import *
from train import build
from architectures import GoalHead
from base_architectures import build as base_build
from objectives import configure, validate, active_goals, GOALS
import gzip, shutil

def load_model(arm, budget, seed):
    configure(arm)
    path = O / 'runs' / f'{arm}_b{budget}_s{seed}' / 'final.pth'
    result = read(path.parent / 'results.json')
    assert sha(path) == result['checkpoint_sha256']
    expected = result['final_digests']
    state = torch.load(path, map_location='cpu', weights_only=True)
    m = build(arm, seed)
    for k, v in m.items():
        v.load_state_dict(state[k])
        v.eval()
    assert {k: c.digest(v) for k, v in m.items()} == expected
    return (m, path)

def validation(job):
    models, path = load_model(job['arm'], job['budget'], job['seed'])
    h = sha(path)
    root = job_dir(job)
    parts = []
    rows = read(O / 'dataset.json')['confirmation_validation']
    assert len(rows) == 50
    for offset in range(0, 50, 10):
        if stopping():
            return 75
        dest = root / f'validation_part_{offset}.json'
        if dest.exists():
            r = read(dest)
            assert r['checkpoint_sha256'] == h and r['source_sha256'] == sha(O / 'objectives.py')
        else:
            r = validate(models, split='confirmation', records=rows[offset:offset + 10])
            r.update(checkpoint_sha256=h, source_sha256=sha(O / 'objectives.py'))
            atomic(dest, r)
        parts.append(r)
    per = [r for part in parts for r in part['per_match']]
    switch = [r for part in parts for r in part['goal_switching']]
    by = {GOALS[g]: {k: float(np.mean([r[k] for r in per if r['goal'] == GOALS[g]])) for k in ('mse_half', 'cql', 'next_rank_ce', 'action_accuracy', 'mse_half_A_diagnostic', 'chosen_q_rms')} for g in active_goals()}
    result = {'passed': True, 'job': job, 'checkpoint_sha256': h, 'by_goal': by, 'per_match': per, 'goal_switching': switch, 'weights_and_buffers_unchanged': all((x['weights_and_buffers_unchanged'] for x in parts)), 'split': 'reused confirmation50 development', 'parts': 5}
    dest = root / 'validation.json'
    atomic(dest, result)
    task_done(job, {'artifacts': {str(dest): sha(dest)}})
    return 0

def game(path, deal, key, seat):
    events = [json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()]
    assert events and events[-1]['type'] == 'end_game', 'Unfinished game log'
    assert events[0]['seed'] == [deal, key] and events[0]['names'][seat] == 'challenger' and (events[0]['names'].count('baseline') == 3)
    ledger = audit.inspect_scores([dict(events[0], names=[f'seat_{k}' for k in range(4)]), *events[1:]])
    rank = ledger['rank_by_player'][seat]
    trajectory = [dict(e, meta={k: v for k, v in e['meta'].items() if k != 'eval_time_ns'}) if 'meta' in e else e for e in events]
    return {'deal': deal, 'seat': seat, 'rank': int(rank + 1), 'points': float(PTS[rank]), 'final_scores': ledger['final_scores'], 'rounds': ledger['rounds'], 'sha256': sha(path), 'event_sha256': hashlib.sha256(json.dumps(trajectory, sort_keys=True, separators=(',', ':')).encode()).hexdigest(), 'event_hash_excludes': ['meta.eval_time_ns'], 'log_path': str(path)}

def run_batch(directory, dest, start, key, count, challenger, opponent, identity):
    from libriichi.arena import OneVsThree
    if dest.exists():
        saved = read(dest)
        assert saved['identity'] == identity
        for r in saved['rows']:
            assert game(pathlib.Path(r['log_path']), r['deal'], key, r['seat']) == r
        return saved
    retained = {}
    interrupted = None
    invalid = []
    if directory.exists():
        interrupted = directory.parent / 'interruptions' / (directory.name + '_' + str(time.time_ns()))
        interrupted.parent.mkdir(parents=True, exist_ok=True)
        assert directory.resolve().is_relative_to(O.resolve()) and interrupted.resolve().is_relative_to(O.resolve())
        directory.rename(interrupted)
        for deal in range(start, start + count):
            for seat, suffix in enumerate('abcd'):
                path = interrupted / f'{deal}_{key}_{suffix}.json.gz'
                if not path.exists():
                    continue
                try:
                    retained[deal, seat] = game(path, deal, key, seat)['event_sha256']
                except Exception as e:
                    invalid.append({'path': str(path), 'error': repr(e)})
        atomic(interrupted / 'recovery_inventory.json', {'valid_complete_games': len(retained), 'invalid_partial_files': invalid, 'reason': 'Native arena exposes no mid-game state. Replay only this unfinished fixed32-game batch, preserve and compare previously completed game events.'})
    hist = list(OneVsThree(disable_progress_bar=True, log_dir=str(directory)).py_vs_py(challenger=challenger, champion=opponent, seed_start=(start, key), seed_count=count))
    rows = [game(directory / f'{deal}_{key}_{suffix}.json.gz', deal, key, seat) for deal in range(start, start + count) for seat, suffix in enumerate('abcd')]
    assert np.bincount([r['rank'] - 1 for r in rows], minlength=4).tolist() == hist
    for r in rows:
        if (r['deal'], r['seat']) in retained:
            assert r['event_sha256'] == retained[r['deal'], r['seat']], 'Replayed completed-game trajectory differs; preserve both and stop'
    saved = {'identity': identity, 'rows': rows, 'histogram': hist, 'recovery': {'preserved_directory': str(interrupted) if interrupted else None, 'complete_games_reproduced': len(retained), 'invalid_partial_files': invalid}, 'completed_unix': time.time()}
    atomic(dest, saved)
    return saved

def arena(job):
    from engine import MortalEngine
    from libriichi.arena import OneVsThree
    if job.get('fresh'):
        gate = read(O / 'analysis_b4.json')['fresh_gate']
        if not gate['passed']:
            task_done(job, {'skipped': True, 'reason': 'Prespecified4-unit screen did not pass'})
            return 0
    ap = PLAN['fresh'] if job.get('fresh') else PLAN['arena']
    key = ap['key']
    seed = job['seed']
    models, path = load_model(job['arm'], job['budget'], seed)
    goal = 0 if job['arm'] == 'PW' else job['goal']
    head = GoalHead(models['current_dqn'], models['conditioner'], goal) if job['arm'] != 'A' else models['current_dqn']

    class CheckedEngine(MortalEngine):

        def react_batch(self, obs, masks, invisible_obs):
            assert invisible_obs is None and all((np.isfinite(x).all() for x in obs))
            a, q, m, g = super().react_batch(obs, masks, invisible_obs)
            for aa, qq, mm in zip(a, q, m):
                assert mm[aa] and np.isfinite(np.asarray(qq)[np.asarray(mm, dtype=bool)]).all()
            return (a, q, m, g)

    def engine(brain, dqn, name):
        return CheckedEngine(brain, dqn, is_oracle=False, version=3, device=torch.device('cuda:0'), enable_amp=False, enable_quick_eval=True, enable_rule_based_agari_guard=False, name=name)
    challenger = engine(models['mortal'], head, 'challenger')
    oppath = weight_path('opponent')
    s = torch.load(oppath, map_location='cpu', weights_only=True)
    om = base_build(s['config'], PLAN['seeds'][0])
    for k, m in om.items():
        m.load_state_dict(s[k])
        m.eval()
    opponent = engine(om['mortal'], om['current_dqn'], 'baseline')
    identity = {'job': job, 'checkpoint_sha256': sha(path), 'opponent_sha256': sha(oppath), 'plan_sha256': sha(O / 'plan.json'), 'source_sha256': sha(O / 'evaluate.py')}
    root = O / 'arena' / job['id']
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    assert identity['opponent_sha256'] == read(O.parent / 'label_ab_20261113/arena_results.json')['opponent_sha256']
    for offset in range(0, ap['deals'], 8):
        if stopping():
            return 75
        start = ap['start'] + offset if job.get('fresh') else ap['deal_start'] + offset
        atomic(O / 'worker_progress.json', {'job': job, 'stage': 'arena_batch', 'deal_start': start, 'games_committed': len(rows), 'games_total': ap['deals'] * 4, 'unix': time.time()})
        batch = run_batch(root / f'd{start}', root / f'd{start}.json', start, key, 8, challenger, opponent, identity)
        rows.extend(batch['rows'])
        atomic(root / 'progress.json', {'games': len(rows), 'total': ap['deals'] * 4, 'last_completed_deal': start + 7, 'unix': time.time()})
    dest = root / 'results.json'
    atomic(dest, {'passed': True, 'job': job, 'records': rows, 'identity': identity})
    task_done(job, {'artifacts': {str(dest): sha(dest)}})
    return 0
