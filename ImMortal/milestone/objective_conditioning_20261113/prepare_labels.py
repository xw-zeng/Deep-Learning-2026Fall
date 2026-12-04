from project import weight_path
from env import *

def main():
    assert not (O / 'data_ready.json').exists()
    p = read(O / 'protocol.json')
    ds = read(O / 'dataset.json')
    rows = ds['train'] + ds['screen_validation'] + ds['confirmation_validation']
    old = dict(np.load(O / 'rewards_A.npz', allow_pickle=False))
    state = torch.load(weight_path('grp'), map_location='cpu', weights_only=True)
    assert {r['match_id'] for r in ds['train']} <= set(state['training_ids']) and (not {r['match_id'] for r in rows[800:]} & set(state['training_ids']))
    grp = c.GRP()
    grp.load_state_dict(state['model'])
    grp.eval()
    xs = []
    spans = []
    utility = np.array(p['utilities'], dtype=np.float64).T
    for r in rows:
        with np.load(r['label_file'], allow_pickle=False) as z:
            features = z['p0_grp_feature']
            ranks = z['p0_rank_by_player']
        start = len(xs)
        xs.extend((torch.from_numpy(features[:k + 1].copy()) for k in range(len(features))))
        spans.append((r['match_id'], len(features), ranks, start))
    matrices = []
    with torch.inference_mode():
        for i in range(0, len(xs), 256):
            matrices.append(grp.calc_matrix(grp(xs[i:i + 256])).numpy())
    matrices = np.concatenate(matrices)
    assert np.all(matrices >= 0) and np.allclose(matrices.sum(-1), 1.0) and np.allclose(matrices.sum(-2), 1.0)
    raw = {}
    max_diff = 0.0
    max_tel = 0.0
    for mid, n, ranks, start in spans:
        phi = matrices[start:start + n] @ utility
        terminal = utility[ranks]
        reward = np.diff(np.concatenate((phi, terminal[None])), axis=0)
        max_diff = max(max_diff, float(np.max(np.abs(reward[:, :, 0] - old[mid]))))
        assert np.allclose(reward[:, :, 0], old[mid], atol=1e-12, rtol=1e-12)
        max_tel = max(max_tel, float(np.max(np.abs(reward.sum(0) - (terminal - phi[0])))))
        reward[:, :, 0] = old[mid]
        raw[mid] = reward
    sums = np.zeros(3)
    ss = np.zeros(3)
    count = 0
    train_ids = []
    for r in ds['train']:
        train_ids.append(r['match_id'])
        with np.load(r['label_file'], allow_pickle=False) as z:
            for player in range(4):
                yy = raw[r['match_id']][z[f'p{player}_at_kyoku'], player]
                sums += yy.sum(0)
                ss += (yy * yy).sum(0)
                count += len(yy)
    assert count == 524069
    means = sums / count
    std = np.sqrt(ss / count - means ** 2)
    alpha = std[0] / std
    alpha[0] = 1.0
    assert np.isfinite(alpha).all() and (alpha > 0).all()
    scaled = {mid: reward * alpha for mid, reward in raw.items()}
    for mid in old:
        assert np.array_equal(scaled[mid][:, :, 0], old[mid])
    np.savez_compressed(O / 'rewards_raw_goals.npz', **raw)
    np.savez_compressed(O / 'rewards.npz', **scaled)
    p['label_scales'] = alpha.tolist()
    p['scale_fit'] = {'training_action_rows': count, 'mean_raw': means.tolist(), 'std_raw': std.tolist(), 'std_scaled': (std * alpha).tolist(), 'only_train_ids_sha256': hashlib.sha256('\n'.join(train_ids).encode()).hexdigest(), 'centering': False}
    save('protocol.json', p)
    save('data_ready.json', {'passed': True, 'policy_games': 800, 'unique_action_rows': count, 'label_matches': 900, 'standard_target_arrays_byte_identical': True, 'standard_reconstruction_max_abs_error': max_diff, 'telescoping_max_abs_error': max_tel, 'GRP_probabilities_valid': True, 'GRP_hash': sha(weight_path('grp')), 'upstream_GRP_games': 16000, 'policy_development_excluded_from_GRP': True, 'scale_fit_training_only': True, 'scales': alpha.tolist(), 'dataset_sha256': sha(O / 'dataset.json'), 'rewards_sha256': sha(O / 'rewards.npz'), 'raw_rewards_sha256': sha(O / 'rewards_raw_goals.npz')})
    log({'labels_prepared': True, 'scales': alpha.tolist(), 'train_std': std.tolist()})
if __name__ == '__main__':
    import traceback
    try:
        main()
    except BaseException as ex:
        save(f'prepare_labels_failure_{time.time_ns()}.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
