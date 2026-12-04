from env import *
OLD = O.parent / 'label_ab_20261113'
EFF = O.parent / 'training_efficiency_20261112'

def main():
    assert not (O / 'protocol.json').exists(), 'Protocol already exists; do not overwrite'
    prior = read(OLD / 'protocol.json')
    audit0 = read(OLD / 'label_audit.json')
    s = audit0['action_weighted_training_target_statistics']
    alpha = s['A']['std'] / s['B']['std']
    raw = dict(np.load(OLD / 'rewards.npz', allow_pickle=False))
    scaled = {k: v * alpha for k, v in raw.items()}
    ds = read(O / 'dataset.json')
    assert sha(O / 'dataset.json') == sha(OLD / 'dataset.json') and len(raw) == 900
    total = sm = sq = 0.0
    checks = []
    for split, records in ds.items():
        if split not in ('train', 'screen_validation', 'confirmation_validation'):
            continue
        for r in records:
            mid = r['match_id']
            assert sha(r['normalized_file']) == r['normalized_sha256']
            assert np.array_equal(scaled[mid], raw[mid] * alpha)
            with np.load(r['label_file'], allow_pickle=False) as z:
                rank = z['p0_rank_by_player']
                assert np.array_equal(raw[mid], np.tile(PTS[rank], (len(raw[mid]), 1)))
                if split == 'train':
                    for player in range(4):
                        y = scaled[mid][z[f'p{player}_at_kyoku'], player]
                        total += len(y)
                        sm += float(y.sum())
                        sq += float(y @ y)
            checks.append({'match_id': mid, 'split': split, 'raw_hash': hashlib.sha256(raw[mid].tobytes()).hexdigest(), 'scaled_hash': hashlib.sha256(scaled[mid].tobytes()).hexdigest()})
    std = float(np.sqrt(sq / total - (sm / total) ** 2))
    assert abs(std - s['A']['std']) < 1e-09 and total == 524069
    np.savez_compressed(O / 'rewards.npz', **scaled)
    p = {**prior, 'purpose': 'Single-factor terminal-target scale diagnosis; policy data remain800 matches', 'configurations': {'scaled_B': prior['configurations']['terminal_B']}, 'created_unix': time.time(), 'alpha': alpha, 'alpha_fit': 'train-action-weighted std(A)/std(B), no validation/test fitting', 'training_budget': {'new_scaled_runs': 2, 'reused_A_runs': 2, 'reused_raw_B_runs': 2, 'samples_each': 524288, 'policy_games': 800, 'from_random_initialization': True}, 'checkpoint_every': 32768, 'arena_plan': {'exploration_deal_start': 202611400, 'fresh_deal_start': 202611600, 'deal_key': 20261113, 'shared_deal_seeds': 32, 'deal_batch_size': 8, 'seats': 4, 'opponent': 'frozen original baseline seed202611124', 'exploration_new_games': 256, 'exploration_cached_games': 512, 'fresh_conditional_games': 512, 'FP32_all_models': True}, 'analysis': {'exploration': 'Compare S with cached A and B on previously viewed32 deals; descriptive/exploratory, not independent confirmation', 'confirmation_gate': 'mean confirmation50 accuracy S-A >= -0.01 AND pooled exploratory points S-A >=0 AND S-B points >0 in EACH training seed', 'fresh_primary': 'If gate passes,512 fresh A/S games; S-A mean placement points with paired32-deal-cluster20k bootstrap seed202611153; average seats and two fixed training seeds', 'exploration_bootstrap_seed': 202611151, 'validation_bootstrap_seed': 202611152, 'noninferiority_margin': 0.15, 'clear_benefit_gate': 'Fresh primary lower95%CI>0 AND positive S-A in each training seed AND validation accuracy drop<=1pp', 'no_adaptive_extra_games': True, 'data_expansion': 'Not run automatically in this scale-diagnosis task; eligibility only after independent fresh clear-benefit gate', 'validation_status': 'Previously viewed development50; diagnostic only; sealed test unused'}, 'target_S': 'alpha*Z(p) for every action; positive scaling, no centering; objective ordering unchanged but learning/loss balance can change', 'loss': '0.5*MSE(Q_chosen,y)+5*CQL+0.2*next_rank_CE unchanged', 'source_hashes': {n: sha(O / n) for n in ('env.py', 'data.py', 'architectures.py', 'experiment.py')}}
    save('protocol.json', p)
    save('label_audit.json', {'passed': True, 'checks': checks, 'policy_matches': 800, 'alpha': alpha, 'coefficient_fit_split': 'train only', 'raw_std': s['B']['std'], 'scaled_std': std, 'A_std': s['A']['std'], 'scaled_mean': sm / total, 'actions': total, 'raw_reward_sha256': sha(OLD / 'rewards.npz'), 'scaled_reward_sha256': sha(O / 'rewards.npz'), 'dataset_sha256': sha(O / 'dataset.json')})
    save('data_ready.json', {'passed': True, 'train_matches': 800, 'unique_action_rows': total, 'rewards_scaled': True, 'alpha': alpha, 'test_untouched': True})
    log({'prepared': True, 'alpha': alpha, 'target_std': std, 'audit_matches': len(checks)})
if __name__ == '__main__':
    main()
