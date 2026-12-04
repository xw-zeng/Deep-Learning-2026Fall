from env import *
from quality import jobs
import subprocess, traceback

def preflight():
    from architectures import build
    from data import Feed
    old = O.parent / 'training_efficiency_20261112'
    p = read(O / 'protocol.json')
    cfg = p['configurations']['terminal_B']
    out = []
    for z in p['confirmation_seeds']:
        models = build(cfg, z)
        initial = {k: c.digest(m) for k, m in models.items()}
        a = read(old / f'confirm_combined_impl_s{z}_results.json')
        assert cfg == a['config'] and initial == a['initial_digests']
        out.append({'seed': z, 'exact_initial_states_equal_A': True})
        del models
        torch.cuda.empty_cache()
    fa, fb = (Feed(512, 'native'), Feed(512, 'native'))
    fa.stream.rewards = dict(np.load(old / 'rewards.npz', allow_pickle=False))
    diff = 0
    for _ in range(3):
        a, b = (fa.next(), fb.next())
        for k in ('obs', 'mask', 'actions', 'next_rank', 'ids'):
            assert np.array_equal(a[k], b[k])
        diff += int(np.count_nonzero(a['target'] != b['target']))
        for target, identity in zip(b['target'], b['ids']):
            epoch, index, player, row = identity
            mid = fb.stream.records[index]['match_id']
            assert target == fb.stream.rewards[mid][0, player]
    fa.close()
    fb.close()
    assert diff > 0
    save('preflight.json', {'passed': True, 'initialization_checks': out, 'paired_observation_mask_action_aux_id_rows_verified': 1536, 'only_changed_batch_field': 'target', 'different_targets': diff})
    log({'preflight_passed': True})

def main():
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 2 * 3600)
    preflight()
    p = read(O / 'protocol.json')
    for z in p['confirmation_seeds']:
        jobs(['terminal_B'], 'confirm', z)
    save('pipeline_status.json', {'stage': 'common_validation', 'training_completed': 2})
    for stage in ('validation', 'arena'):
        check()
        subprocess.run([sys.executable, '-B', 'evaluate_ab.py', stage], cwd=O, check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    save('pipeline_status.json', {'stage': 'evaluations_completed', 'new_B_training_runs': 2, 'reused_A_training_runs': 2, 'fresh_arena_games': 512})
if __name__ == '__main__':
    try:
        main()
    except BaseException as ex:
        save('pipeline_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
