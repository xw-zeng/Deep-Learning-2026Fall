"""Shared diagnostic targets and fresh paired deals; A weights are read-only."""
from env import *
from architectures import build
from experiment import transfer
import gzip, traceback
OLD = O.parent / 'training_efficiency_20261112'

def trained(arm, seed):
    root, name = (O, 'terminal_B') if arm == 'B' else (OLD, 'combined_impl' if arm == 'A' else 'baseline')
    tag = f'confirm_{name}_s{seed}'
    r = read(root / (tag + '_results.json'))
    assert r['passed'] and r['samples'] == 524288
    path = root / f'{tag}_n524288.pth'
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['sample_hash'] == r['sample_order_sha256']
    models = build(state['config'], seed)
    for k, m in models.items():
        m.load_state_dict(state[k])
        m.eval()
    assert {k: c.digest(m) for k, m in models.items()} == r['final_digests']
    return (models, path)

def validation():
    p = read(O / 'protocol.json')
    ds = read(O / 'dataset.json')
    records = ds['confirmation_validation']
    ra = dict(np.load(OLD / 'rewards.npz', allow_pickle=False))
    rb = dict(np.load(O / 'rewards.npz', allow_pickle=False))
    all_results = []
    for z in p['confirmation_seeds']:
        for arm in ('A', 'B'):
            dest = O / f'validation_{arm}_s{z}.json'
            if dest.exists():
                all_results.append(read(dest))
                continue
            models, path = trained(arm, z)
            before = {k: c.digest(m) for k, m in models.items()}
            out = []
            with torch.inference_mode():
                for r in records:
                    check()
                    n = 0
                    correct = 0
                    sums = np.zeros(4)
                    chosen_sum = chosen_sq = 0.0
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
                            ya = torch.tensor(ra[r['match_id']][lab['at_kyoku'][sl], player], device='cuda', dtype=torch.float32)
                            yb = torch.tensor(rb[r['match_id']][lab['at_kyoku'][sl], player], device='cuda', dtype=torch.float32)
                            terms = torch.stack((0.5 * (chosen - ya).square().mean(), 0.5 * (chosen - yb).square().mean(), q.float().logsumexp(-1).mean() - chosen.mean(), torch.nn.functional.cross_entropy(logits.float(), b['next_rank'])))
                            assert torch.isfinite(terms).all()
                            sums += terms.cpu().numpy() * nn
                            correct += int((q.argmax(1) == b['actions']).sum())
                            n += nn
                            chosen_sum += float(chosen.sum())
                            chosen_sq += float(chosen.square().sum())
                    out.append({'match_id': r['match_id'], 'actions': n, 'action_accuracy': correct / n, 'mse_half_A': float(sums[0] / n), 'mse_half_B': float(sums[1] / n), 'cql': float(sums[2] / n), 'next_rank_ce': float(sums[3] / n), 'chosen_q_mean': chosen_sum / n, 'chosen_q_rms': float(np.sqrt(chosen_sq / n))})
            assert before == {k: c.digest(m) for k, m in models.items()}
            result = {'arm': arm, 'seed': z, 'checkpoint_sha256': sha(path), 'weights_and_buffers_unchanged': True, 'matches': 50, 'mean': {k: float(np.mean([r[k] for r in out])) for k in out[0] if k not in ('match_id', 'actions')}, 'per_match': out, 'interpretation': 'Both models evaluated against both diagnostic target definitions. Own-target MSE is not directly comparable policy quality. Previously used development cohort.'}
            save(dest, result)
            all_results.append(result)
            log({'validation_done': arm, 'seed': z, 'metrics': result['mean']})
            del models
            torch.cuda.empty_cache()
    save('validation_results.json', {'completed': True, 'records': all_results})

def inspect_game(path, deal, key, seat):
    es = [json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()]
    assert es[0]['seed'] == [deal, key] and es[0]['names'][seat] == 'challenger' and (es[0]['names'].count('baseline') == 3)
    ledger = audit.inspect_scores([dict(es[0], names=[f'seat_{k}' for k in range(4)]), *es[1:]])
    rank = ledger['rank_by_player'][seat]
    return {'deal': deal, 'seat': seat, 'rank': int(rank + 1), 'points': float(PTS[rank]), 'final_scores': ledger['final_scores'], 'rounds': ledger['rounds'], 'sha256': sha(path)}

def arena():
    from engine import MortalEngine
    from libriichi.arena import OneVsThree
    p = read(O / 'protocol.json')
    ap = p['arena_plan']
    seeds = p['confirmation_seeds']
    rows = []
    started = time.time()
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
                save('arena_progress.json', {'status': 'running', 'games_completed': len(rows), 'total_games': ap['total_games'], 'model': state['arm'], 'seed': state['seed'], 'deal_start': state['deal_start'], 'inference_batches': state['batches'], 'seconds': time.time() - started})
            return (acts, qs, ms, greedy)

    def engine(arm, z, role):
        m, path = trained(arm, z)
        return (CheckedEngine(m['mortal'], m['current_dqn'], is_oracle=False, version=3, device=torch.device('cuda:0'), enable_amp=False, enable_quick_eval=True, enable_rule_based_agari_guard=False, name=role), sha(path))
    opponent, opponent_sha = engine('opponent', seeds[0], 'baseline')
    for j, z in enumerate(seeds):
        for arm in ('A', 'B') if j == 0 else ('B', 'A'):
            challenger, checkpoint_sha = engine(arm, z, 'challenger')
            for offset in range(0, ap['shared_deal_seeds'], ap['deal_batch_size']):
                start = ap['deal_start'] + offset
                count = ap['deal_batch_size']
                key = ap['deal_key']
                tag = f'{arm}_s{z}_d{start}'
                directory = O / 'games' / tag
                dest = O / 'arena_batches' / f'{tag}.json'
                state.update(arm=arm, seed=z, deal_start=start, batches=0, last=0.0)
                if dest.exists():
                    saved = read(dest)
                    assert saved['checkpoint_sha256'] == checkpoint_sha and saved['opponent_sha256'] == opponent_sha
                    hist = saved['histogram']
                else:
                    assert not directory.exists(), 'Incomplete batch preserved; inspect before restarting'
                    sim = OneVsThree(disable_progress_bar=True, log_dir=str(directory))
                    hist = list(sim.py_vs_py(challenger=challenger, champion=opponent, seed_start=(start, key), seed_count=count))
                batch = [inspect_game(directory / f'{d}_{key}_{suffix}.json.gz', d, key, k) for d in range(start, start + count) for k, suffix in enumerate('abcd')]
                assert np.bincount([r['rank'] - 1 for r in batch], minlength=4).tolist() == hist
                if dest.exists():
                    assert batch == saved['rows']
                else:
                    save(dest, {'checkpoint_sha256': checkpoint_sha, 'opponent_sha256': opponent_sha, 'histogram': hist, 'rows': batch})
                rows.extend((dict(r, arm=arm, training_seed=z) for r in batch))
                save('arena_progress.json', {'status': 'batch_completed', 'games_completed': len(rows), 'total_games': ap['total_games'], 'seconds': time.time() - started})
                log({'games_completed': len(rows), 'total_games': ap['total_games']})
            del challenger
            torch.cuda.empty_cache()
    assert len(rows) == ap['total_games']
    save('arena_results.json', {'completed': True, 'records': rows, 'opponent_sha256': opponent_sha, 'source_sha256': sha(O / 'evaluate_ab.py'), 'protocol_sha256': sha(O / 'protocol.json'), 'precision': 'FP32', 'seconds': time.time() - started})
if __name__ == '__main__':
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 2 * 3600)
    try:
        if sys.argv[1] == 'validation':
            validation()
        elif sys.argv[1] == 'arena':
            arena()
    except BaseException as ex:
        save('evaluation_failure.json', {'stage': sys.argv[1], 'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
