"""Lock the selected recipe and prepare terminal labels on the existing cohort."""
from project import DATA_ROOT, read_json
import pathlib, shutil, json, hashlib, time
O = pathlib.Path(__file__).resolve().parent
OLD = O.parent / 'training_efficiency_20261112'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return read_json(p)

def save(n, x):
    (O / n).write_text(json.dumps(x, indent=2), encoding='utf8')

def main():
    assert not (O / 'protocol.json').exists(), 'Preparation already frozen'
    for n in ('dataset.json',):
        shutil.copy2(OLD / n, O / n)
    from env import np, audit, R, PTS
    import gzip
    cfg = read(OLD / 'derived_configurations.json')['configurations']['combined_impl']
    p = read(OLD / 'protocol.json')
    seeds = read(OLD / 'confirmation_selection.json')['seeds']
    save('locked_recipe.json', {'config': cfg, 'selected_from': str(OLD), 'selection_basis': '~70% measured training saving, prediction tolerances met, small eight-deal noninferiority pilot supported; provisional selected recipe, not general strength certification', 'original_result_files': [f'confirm_combined_impl_s{z}_results.json' for z in seeds], 'frozen_unix': time.time()})
    ds = read(O / 'dataset.json')
    index = read(DATA_ROOT / 'artifact_index.json')
    with np.load(OLD / 'rewards.npz', allow_pickle=False) as f:
        A = {k: f[k] for k in f.files}
    B = {}
    checks = []
    dist = {'A': [], 'B': []}
    total_actions = 0
    for split in ('train', 'screen_validation', 'confirmation_validation'):
        for rec in ds[split]:
            mid = rec['match_id']
            path = pathlib.Path(rec['normalized_file'])
            assert sha(path) == rec['normalized_sha256']
            label = pathlib.Path(rec['label_file'])
            assert sha(label) == index[mid]['label_file_sha256']
            es = [json.loads(x) for x in gzip.decompress(path.read_bytes()).decode().splitlines()]
            ledger = audit.inspect_scores(es)
            with np.load(label, allow_pickle=False) as z:
                ranks = z['p0_rank_by_player']
                assert np.array_equal(ranks, ledger['rank_by_player'])
                n = len(z['p0_grp_feature'])
                assert A[mid].shape == (n, 4)
                final = PTS[ranks]
                B[mid] = np.broadcast_to(final, (n, 4)).copy()
                rows = 0
                assert sorted(ranks.tolist()) == [0, 1, 2, 3] and np.allclose(B[mid].sum(1), 0)
                for player in range(4):
                    assert np.array_equal(ranks, z[f'p{player}_rank_by_player'])
                    at = z[f'p{player}_at_kyoku']
                    count = len(at)
                    rows += count
                    assert len(z[f'p{player}_actions']) == count and np.all(at >= 0) and np.all(at < n)
                    assert np.all(B[mid][at, player] == final[player])
                    if split == 'train':
                        dist['A'].append(A[mid][at, player])
                        dist['B'].append(B[mid][at, player])
                assert rows == rec['audit_rows']
                if split == 'train':
                    total_actions += rows
            checks.append({'match_id': mid, 'split': split, 'rounds': n, 'actions': rows, 'rank_by_player': ranks.tolist(), 'normalized_sha256': sha(path), 'label_sha256': sha(label)})
    assert total_actions == 524069 and len(B) == 900
    np.savez_compressed(O / 'rewards.npz', **B)
    stats = {}
    for name, xs in dist.items():
        x = np.concatenate(xs)
        stats[name] = {'actions': len(x), 'mean': float(x.mean()), 'std': float(x.std()), 'rms': float(np.sqrt((x * x).mean())), 'quantiles': np.quantile(x, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).tolist()}
    save('label_audit.json', {'passed': True, 'matches_verified': 900, 'training_actions': total_actions, 'raw_scoring_rank_checks': checks, 'action_weighted_training_target_statistics': stats, 'A_reward_sha256': sha(OLD / 'rewards.npz'), 'B_reward_sha256': sha(O / 'rewards.npz'), 'points': PTS.tolist(), 'scale_transform': 'none; both raw placement-point units; fixed loss weights; horizon and scale mechanisms not separately identified', 'future_outcome_used_as': 'supervised target only; never encoder input', 'source_data_py_unchanged': sha(O / 'data.py') == sha(OLD / 'data.py')})
    save('data_ready.json', {'passed': True, 'policy_training_matches': 800, 'train_action_rows': total_actions, 'development_validation_matches': 100, 'reward_hash': sha(O / 'rewards.npz'), 'dataset_hash': sha(O / 'dataset.json'), 'target': 'B terminal placement points per recorded action', 'test_seal_untouched': True})
    protocol = {k: p[k] for k in ('phase_samples', 'schedule', 'numerics', 'hardware')}
    protocol.update(purpose='Stage2 label A/B then prospectively specified fresh paired games; expand data only after clear benefit', configurations={'terminal_B': cfg}, confirmation_seeds=seeds, created_unix=time.time(), target_A='Phi(k+1,p)-Phi(k,p), terminal Phi=Z(p); existing combined_impl checkpoints reused', target_B='Z(p) for every action in every round, gamma1, no scaling', loss='0.5*MSE(Q_chosen,y)+5*CQL+0.2*next_rank_CE; unchanged', training_budget={'new_B_runs': 2, 'reused_A_runs': 2, 'samples_each': 524288, 'policy_games': 800, 'from_random_initialization': True}, arena_plan={'deal_start': 202611400, 'deal_key': 20261113, 'shared_deal_seeds': 32, 'deal_batch_size': 8, 'seats': 4, 'models': 4, 'total_games': 512, 'opponent': 'frozen original baseline seed202611124', 'FP32_all_models': True}, analysis={'primary': 'B-minus-A mean placement points, average two fixed training seeds and four rotated seats per deal; paired deal-cluster bootstrap20k with seed202611133', 'clear_benefit_gate': '95% lower bound >0 AND positive mean difference in each training seed AND validation action accuracy drop <=1pp; then consider first nested1600-policy-game experiment, not full data', 'noninferiority_margin': 0.15, 'no_adaptive_extra_games': True, 'validation_status': 'Previously viewed development50; diagnostic, not fresh test', 'cross_target_mse': 'Report MSE against both A and B target definitions for both models; never infer policy superiority from own-target loss'}, source_hashes={n: sha(O / n) for n in ('env.py', 'architectures.py', 'data.py', 'experiment.py')})
    save('protocol.json', protocol)
    (O / 'LABEL_DEFINITION.md').write_text("# Locked label comparison\n\nA uses the existing round-level GRP placement-point change. B uses the actual\nterminal placement points Z for every recorded action by that player. Points\nare [3,1.5,0,-4.5], gamma is 1, and the existing next-round auxiliary rank target\nis unchanged. Pinned upstream reward_calculator.py, dataloader.py and train.py\nwere read: the upstream target discounts the current ROUND reward, not the sum\nof all remaining round rewards. A was never merely a raw round-score target.\n\nB is an undiscounted Monte Carlo outcome regression under the historical\nbehavior policy, not an optimal-action target or an online RL experiment.\nThere is no repeated accumulation of Z across future steps in this code.\nFuture results are supervision only, not observations. The terminal labels were\nchecked against independently replayed final score/rank ledgers for all900\ntraining/development matches. Sealed test matches are excluded.\n\nNo normalization is added in the first comparison. Loss coefficients and all\ntraining settings stay fixed. Horizon, variance and output scale change together;\nthis tests practical target replacement, not an isolated causal horizon effect.\nTraining-only target statistics are recorded in label_audit.json. Own-target MSE\nvalues across arms are not a ranking of policy quality. Common action matching,\nCQL, auxiliary CE, and actual paired match outcomes are reported separately.\n\nA's existing two selected-recipe runs are reused. B alone is newly trained,\nfrom the identical random initial states and identical ordered sample budgets.\nBoth arms receive new evaluations on32 preregistered common deal seeds against\nthe same previously frozen opponent. Older eight-deal outcomes are not pooled\ninto the primary estimate. Decision rules are fixed in protocol.json.\n", encoding='utf8')
    print(json.dumps({'prepared': True, 'target_stats': stats, 'new_training_runs': 2, 'fresh_arena_games': 512}))
if __name__ == '__main__':
    main()
