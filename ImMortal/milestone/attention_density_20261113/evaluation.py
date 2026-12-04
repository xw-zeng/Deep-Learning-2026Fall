"""Frozen confirmation evaluation. Never selects configurations or resumes A/B."""
from env import *
from architectures import build
from experiment import validate
import gzip, traceback

def selection():
    s = read(O / 'confirmation_selection.json')
    assert s['derived_configurations_sha256'] == sha(O / 'derived_configurations.json')
    assert s['followup_after_previous_results']
    return s

def trained(name, seed):
    s = selection()
    n = s['samples_each']
    tag = f'confirm_{name}_s{seed}'
    root = O.parent / 'training_efficiency_20261112' if name == 'baseline' else O
    r = read(root / (tag + '_results.json'))
    assert r['passed'] and r['samples'] == n
    path = root / f'{tag}_n{n}.pth'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['sample_hash'] == r['sample_order_sha256']
    models = build(state['config'], seed)
    for k, m in models.items():
        m.load_state_dict(state[k])
        m.eval()
    assert {k: c.digest(m) for k, m in models.items()} == r['final_digests']
    return (models, path)

def heldout():
    s = selection()
    out = []
    for seed in s['seeds']:
        for name in s['names']:
            check()
            tag = f'confirm_{name}_s{seed}'
            dest = O / (tag + '_heldout.json')
            if dest.exists():
                out.append(read(dest))
                continue
            models, path = trained(name, seed)
            before = {k: c.digest(m) for k, m in models.items()}
            v = validate(models, split='confirmation', limit=50)
            assert before == {k: c.digest(m) for k, m in models.items()}, 'evaluation mutated model'
            r = {'name': name, 'seed': seed, 'checkpoint_sha256': sha(path), 'selection_sha256': sha(O / 'confirmation_selection.json'), 'validation': v, 'weights_and_buffers_unchanged': True}
            save(dest.name, r)
            out.append(r)
            del models
            torch.cuda.empty_cache()
            log({'heldout_completed': tag, 'metrics': v['mean']})
    save('confirmation_heldout.json', {'completed': True, 'runs': out, 'test_seal_untouched': True})

def game(path, deal, key, seat):
    es = [json.loads(l) for l in gzip.decompress(path.read_bytes()).decode().splitlines()]
    assert es[0]['seed'] == [deal, key] and es[0]['names'][seat] == 'challenger' and (es[0]['names'].count('baseline') == 3)
    ledger = [dict(es[0], names=[f'seat_{p}' for p in range(4)]), *es[1:]]
    scores = audit.inspect_scores(ledger)
    rank = scores['rank_by_player'][seat]
    return {'deal': deal, 'seat': seat, 'rank': rank + 1, 'points': float(PTS[rank]), 'final_scores': scores['final_scores'], 'rounds': scores['rounds'], 'sha256': sha(path)}

def arena():
    from engine import MortalEngine
    from libriichi.arena import OneVsThree
    s = selection()
    p = read(O / 'protocol.json')['arena_plan']
    started = time.time()
    all_rows = []
    heartbeat = {'last': 0.0, 'model': None, 'inference_batches': 0}

    class CheckedEngine(MortalEngine):

        def react_batch(self, obs, masks, invisible_obs):
            check()
            assert invisible_obs is None and all((np.isfinite(x).all() for x in obs))
            actions, qs, ms, greedy = super().react_batch(obs, masks, invisible_obs)
            for a, q, m in zip(actions, qs, ms):
                assert m[a] and np.isfinite(np.asarray(q)[np.asarray(m, dtype=bool)]).all()
            heartbeat['inference_batches'] += 1
            if time.time() - heartbeat['last'] > 15:
                heartbeat['last'] = time.time()
                save('arena_progress.json', {'status': 'running_batched_games', 'model': heartbeat['model'], 'games_completed': len(all_rows), 'total_games': p['total_games'], 'inference_batches': heartbeat['inference_batches'], 'seconds_this_process': time.time() - started})
            return (actions, qs, ms, greedy)

    def engine(name, seed, role):
        models, path = trained(name, seed)
        e = CheckedEngine(models['mortal'], models['current_dqn'], is_oracle=False, version=3, device=torch.device('cuda:0'), enable_amp=False, enable_quick_eval=True, enable_rule_based_agari_guard=False, name=role)
        return (e, sha(path))
    champion, champion_sha = engine('baseline', s['seeds'][0], 'baseline')
    for i, seed in enumerate(s['seeds']):
        for name in s['names'] if i == 0 else list(reversed(s['names'])):
            challenger, checkpoint_sha = engine(name, seed, 'challenger')
            tag = f'{name}_s{seed}'
            check()
            key = p['deal_key']
            directory = O / 'arena_games_batched' / tag
            dest = O / 'arena_batches' / f'{tag}.json'
            heartbeat.update(model=tag, inference_batches=0, last=0.0)
            if dest.exists():
                saved = read(dest)
                assert saved['checkpoint_sha256'] == checkpoint_sha and saved['opponent_sha256'] == champion_sha
                hist = saved['rank_histogram']
            else:
                assert not directory.exists(), 'Incomplete game batch: preserve and inspect before resuming'
                env = OneVsThree(disable_progress_bar=True, log_dir=str(directory))
                hist = list(env.py_vs_py(challenger=challenger, champion=champion, seed_start=(p['deal_start'], key), seed_count=p['shared_deal_seeds']))
            rows = [game(directory / f'{deal}_{key}_{suffix}.json.gz', deal, key, seat) for deal in range(p['deal_start'], p['deal_start'] + p['shared_deal_seeds']) for seat, suffix in enumerate('abcd')]
            assert np.bincount([r['rank'] - 1 for r in rows], minlength=4).tolist() == hist
            if dest.exists():
                assert rows == saved['rows']
            else:
                save(dest, {'checkpoint_sha256': checkpoint_sha, 'opponent_sha256': champion_sha, 'rank_histogram': hist, 'rows': rows, 'deal_batch_size': p['shared_deal_seeds']})
            all_rows.extend((dict(r, name=name, training_seed=seed) for r in rows))
            status = {'status': 'model_batch_completed', 'model': tag, 'games_completed': len(all_rows), 'total_games': p['total_games'], 'seconds_this_process': time.time() - started}
            save('arena_progress.json', status)
            log(status)
            del challenger
            torch.cuda.empty_cache()
    assert len(all_rows) == p['total_games']
    save('arena_results.json', {'completed': True, 'records': all_rows, 'opponent_sha256': champion_sha, 'opponent_name': f"baseline_s{s['seeds'][0]}", 'inference_precision': 'FP32 for all engines', 'deal_batch_size': p['shared_deal_seeds'], 'runtime_source_sha256': sha(O / 'evaluation.py'), 'seconds_this_process': time.time() - started, 'test_seal_untouched': True})
if __name__ == '__main__':
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 4 * 3600)
    try:
        if sys.argv[1] == 'heldout':
            heldout()
        elif sys.argv[1] == 'arena':
            arena()
    except BaseException as ex:
        save('evaluation_failure.json', {'command': sys.argv[1], 'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
