from env import *
from architectures import build
from experiment import transfer
import gzip, traceback
EFF = O.parent / 'training_efficiency_20261112'
AB = O.parent / 'label_ab_20261113'

def location(arm, seed):
    root, name = (O, 'scaled_B') if arm == 'S' else (AB, 'terminal_B') if arm == 'B' else (EFF, 'combined_impl' if arm == 'A' else 'baseline')
    return (root, f'confirm_{name}_s{seed}')

def trained(arm, seed):
    root, tag = location(arm, seed)
    r = read(root / (tag + '_results.json'))
    assert r['passed'] and r['samples'] == 524288
    path = root / f'{tag}_n524288.pth'
    s = torch.load(path, map_location='cpu', weights_only=True)
    assert s['sample_hash'] == r['sample_order_sha256']
    models = build(s['config'], seed)
    for k, m in models.items():
        m.load_state_dict(s[k])
        m.eval()
    assert {k: c.digest(m) for k, m in models.items()} == r['final_digests']
    return (models, path)

def validation():
    p = read(O / 'protocol.json')
    records = read(O / 'dataset.json')['confirmation_validation']
    targets = [dict(np.load(root / 'rewards.npz', allow_pickle=False)) for root in (EFF, AB, O)]
    all_results = list(read(AB / 'validation_results.json')['records'])
    for z in p['confirmation_seeds']:
        dest = O / f'validation_S_s{z}.json'
        if dest.exists():
            all_results.append(read(dest))
            continue
        models, path = trained('S', z)
        before = {k: c.digest(m) for k, m in models.items()}
        out = []
        with torch.inference_mode():
            for r in records:
                check()
                n = correct = 0
                sums = np.zeros(5)
                qs = qss = 0.0
                for g in c.loader().load_gz_log_files([r['normalized_file']])[0]:
                    player, obs, lab = c.extract(g)
                    for i in range(0, len(obs), 256):
                        sl = slice(i, i + 256)
                        nn = len(obs[sl])
                        b = transfer({'obs': np.stack(obs[sl]), 'mask': lab['masks'][sl], 'actions': lab['actions'][sl], 'next_rank': lab['next_rank'][sl]})
                        phi = models['mortal'](b['obs'])
                        q = models['current_dqn'](phi, b['mask'])
                        chosen = q.gather(1, b['actions'][:, None]).squeeze(1).float()
                        logits, = models['aux_net'](phi)
                        ys = [torch.tensor(t[r['match_id']][lab['at_kyoku'][sl], player], device='cuda', dtype=torch.float32) for t in targets]
                        terms = torch.stack([*(0.5 * (chosen - y).square().mean() for y in ys), q.float().logsumexp(-1).mean() - chosen.mean(), torch.nn.functional.cross_entropy(logits.float(), b['next_rank'])])
                        assert torch.isfinite(terms).all()
                        sums += terms.cpu().numpy() * nn
                        correct += int((q.argmax(1) == b['actions']).sum())
                        n += nn
                        qs += float(chosen.sum())
                        qss += float(chosen.square().sum())
                out.append({'match_id': r['match_id'], 'actions': n, 'action_accuracy': correct / n, 'mse_half_A': float(sums[0] / n), 'mse_half_B': float(sums[1] / n), 'mse_half_S': float(sums[2] / n), 'cql': float(sums[3] / n), 'next_rank_ce': float(sums[4] / n), 'chosen_q_mean': qs / n, 'chosen_q_rms': float(np.sqrt(qss / n))})
        assert before == {k: c.digest(m) for k, m in models.items()}
        result = {'arm': 'S', 'seed': z, 'checkpoint_sha256': sha(path), 'weights_and_buffers_unchanged': True, 'matches': 50, 'mean': {k: float(np.mean([r[k] for r in out])) for k in out[0] if k not in ('match_id', 'actions')}, 'per_match': out, 'interpretation': 'Previously viewed development50; raw A/B cross-target MSE plus own scaled-target MSE. Q values are in different learned scales, not directly calibrated utilities.'}
        save(dest, result)
        all_results.append(result)
        log({'validation_done': z, 'metrics': result['mean']})
        del models
        torch.cuda.empty_cache()
    save('validation_results.json', {'completed': True, 'cached_A_B_reused': True, 'records': all_results})

def inspect_game(path, deal, key, seat):
    es = [json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()]
    assert es[0]['seed'] == [deal, key] and es[0]['names'][seat] == 'challenger' and (es[0]['names'].count('baseline') == 3)
    ledger = audit.inspect_scores([dict(es[0], names=[f'seat_{k}' for k in range(4)]), *es[1:]])
    rank = ledger['rank_by_player'][seat]
    return {'deal': deal, 'seat': seat, 'rank': int(rank + 1), 'points': float(PTS[rank]), 'final_scores': ledger['final_scores'], 'rounds': ledger['rounds'], 'sha256': sha(path)}

def arena(mode):
    from engine import MortalEngine
    from libriichi.arena import OneVsThree
    assert mode in ('exploration', 'fresh')
    if mode == 'fresh':
        assert read(O / 'screen_decision.json')['run_fresh_confirmation']
    p = read(O / 'protocol.json')
    ap = p['arena_plan']
    seeds = p['confirmation_seeds']
    rows = []
    started = time.time()
    base = ap['exploration_deal_start' if mode == 'exploration' else 'fresh_deal_start']
    total = 256 if mode == 'exploration' else 512
    state = {'last': 0.0, 'arm': None, 'seed': None, 'deal_start': None, 'batches': 0}

    class CheckedEngine(MortalEngine):

        def react_batch(self, obs, masks, invisible_obs):
            check()
            assert invisible_obs is None and all((np.isfinite(o).all() for o in obs))
            acts, qs, ms, greedy = super().react_batch(obs, masks, invisible_obs)
            for a, q, m in zip(acts, qs, ms):
                assert m[a] and np.isfinite(np.asarray(q)[np.asarray(m, dtype=bool)]).all()
            state['batches'] += 1
            if time.time() - state['last'] > 15:
                state['last'] = time.time()
                save('arena_progress.json', {'status': 'running', 'mode': mode, 'games_completed': len(rows), 'total_games': total, 'model': state['arm'], 'seed': state['seed'], 'deal_start': state['deal_start'], 'inference_batches': state['batches'], 'seconds': time.time() - started})
            return (acts, qs, ms, greedy)

    def engine(arm, z, role):
        m, path = trained(arm, z)
        return (CheckedEngine(m['mortal'], m['current_dqn'], is_oracle=False, version=3, device=torch.device('cuda:0'), enable_amp=False, enable_quick_eval=True, enable_rule_based_agari_guard=False, name=role), sha(path))
    opponent, opponent_sha = engine('opponent', seeds[0], 'baseline')
    for j, z in enumerate(seeds):
        for arm in ('S',) if mode == 'exploration' else ('A', 'S') if j == 0 else ('S', 'A'):
            challenger, checkpoint_sha = engine(arm, z, 'challenger')
            for offset in range(0, 32, 8):
                start = base + offset
                key = ap['deal_key']
                tag = f'{mode}_{arm}_s{z}_d{start}'
                directory = O / 'games' / tag
                dest = O / 'arena_batches' / f'{tag}.json'
                state.update(arm=arm, seed=z, deal_start=start, batches=0, last=0.0)
                if dest.exists():
                    saved = read(dest)
                    assert saved['checkpoint_sha256'] == checkpoint_sha and saved['opponent_sha256'] == opponent_sha
                    hist = saved['histogram']
                else:
                    assert not directory.exists(), 'Incomplete batch preserved; inspect before recovery'
                    sim = OneVsThree(disable_progress_bar=True, log_dir=str(directory))
                    hist = list(sim.py_vs_py(challenger=challenger, champion=opponent, seed_start=(start, key), seed_count=8))
                batch = [inspect_game(directory / f'{d}_{key}_{suffix}.json.gz', d, key, k) for d in range(start, start + 8) for k, suffix in enumerate('abcd')]
                assert np.bincount([r['rank'] - 1 for r in batch], minlength=4).tolist() == hist
                if dest.exists():
                    assert batch == saved['rows']
                else:
                    save(dest, {'checkpoint_sha256': checkpoint_sha, 'opponent_sha256': opponent_sha, 'histogram': hist, 'rows': batch})
                rows.extend((dict(r, arm=arm, training_seed=z, log_path=str(directory / f"{r['deal']}_{key}_{'abcd'[r['seat']]}.json.gz")) for r in batch))
                save('arena_progress.json', {'status': 'batch_completed', 'mode': mode, 'games_completed': len(rows), 'total_games': total, 'seconds': time.time() - started})
                log({'mode': mode, 'games_completed': len(rows)})
            del challenger
            torch.cuda.empty_cache()
    assert len(rows) == total
    save(f'arena_{mode}.json', {'completed': True, 'mode': mode, 'records': rows, 'opponent_sha256': opponent_sha, 'source_sha256': sha(O / 'evaluate_scaled.py'), 'protocol_sha256': sha(O / 'protocol.json'), 'seconds': time.time() - started})
if __name__ == '__main__':
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 7200)
    try:
        validation() if sys.argv[1] == 'validation' else arena(sys.argv[1])
    except BaseException as ex:
        save('evaluation_failure.json', {'stage': sys.argv[1], 'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
