from env import *
from experiment import configurations
import subprocess, traceback

def main():
    assert read(O / 'data_ready.json')['passed']
    if not (O / 'protocol.json').exists():
        cfg = configurations()
        cfg['baseline_repeat'] = dict(cfg['baseline'])
        names = [n for n in cfg if n not in ('baseline', 'baseline_repeat')]
        order = ['baseline'] + np.random.default_rng(202611123).permutation(names).tolist() + ['baseline_repeat']
        save('protocol.json', {'purpose': 'proposal stage 1: small equal-policy-data efficiency experiments; label A/B stays cancelled', 'created_unix': time.time(), 'configurations': cfg, 'screen_order': order, 'phase_samples': {'screen': 16384, 'refine': 131072, 'confirm': 524288}, 'screen_seed': 202611122, 'confirmation_seeds': [202611124, 202611125], 'data_seed': DATA_SEED, 'baseline_definition': 'Existing reproducible project Mortal v3 b40c192, native streaming, batch128, FP16, AdamW. Not the upstream example TOML, whose values are documented placeholders.', 'labels': 'same fixed original Mortal round GRP deltas for every configuration', 'loss': '0.5 MSE + 5 CQL + 0.2 next-rank CE', 'points': PTS.tolist(), 'gamma': 1, 'data': read(O / 'data_ready.json'), 'schedule': 'linear warmup for min(32768,total_samples/8) seen samples, cosine decay to 10 percent of peak; align progress by samples rather than optimizer steps', 'numerics': 'deterministic kernels; TF32 off; FP32 parameters; fixed FP16 loss scale128; failure rather than skipped updates; validation uniformly FP32', 'initialization_pairing': 'same-architecture default-init arms share exact weights; changed architectures pair random seeds and share DQN/aux initial weights; changed initialization is intentionally different', 'screening': '16384 equal action presentations per candidate, identical boundary-independent sample hash; fixed first16 of 50 screen-validation games; first/last identical baseline controls timing drift. No strength claims from this phase.', 'refinement': 'Up to six promising single-factor candidates plus baseline at131072 samples; then test a combined implementation recipe and a structural variant; keep confirmation50 untouched until selections are frozen.', 'confirmation_plan': 'baseline, selected same-architecture recipe, and selected architecture on that recipe; 524288 equal action presentations per run (~one pass of 524069 rows), two new paired seeds, identical sample sequence. No outcome-dependent extra training.', 'development_tolerances': {'relative_mse_increase': 0.05, 'cql_increase': 0.05, 'action_accuracy_decrease': 0.01, 'interpretation': 'predeclared engineering tolerances, not universal definitions of equal chess strength'}, 'arena_plan': {'shared_deal_seeds': 8, 'seats': 4, 'models': 6, 'total_games': 192, 'opponent': 'same frozen confirmation baseline seed202611124', 'deal_start': 202611200, 'deal_key': 20261112, 'placement_point_noninferiority_margin': 0.15, 'criterion': 'paired deal-bootstrap lower 95% CI of candidate-minus-baseline mean points >= -0.15; insufficient precision means inconclusive, not equivalent', 'role': 'small pilot; report interval width and do not certify large-data/converged strength'}, 'success': 'faster measured end-to-end training with quality meeting predeclared tolerances; separately report fixed-sample comparison and observed time to a common quality threshold; targets not reached are censored', 'do_not_do': ['resume label A/B', 'train policies on16000 games', 'access sealed100 test', 'use released model weights', 'claim training speed from parameter/FLOP reduction alone', 'hide unsupported or failed variants'], 'hardware': {'torch': str(torch.__version__), 'gpu': torch.cuda.get_device_name(), 'bf16_supported': torch.cuda.is_bf16_supported(), 'compile_status': 'Triton not installed; no compiler/toolchain installation in this bounded experiment'}, 'source_hashes': {n: sha(O / n) for n in ('env.py', 'data.py', 'architectures.py', 'experiment.py')}})
    p = read(O / 'protocol.json')
    started = time.time()
    os.environ['EFFICIENCY_DEADLINE'] = str(started + 5400)
    completed = []
    failed = []
    for name in p['screen_order']:
        check()
        tag = f"screen_{name}_s{p['screen_seed']}"
        result = O / (tag + '_results.json')
        if result.exists() and read(result).get('passed'):
            completed.append(name)
            continue
        with (O / (tag + '_stdout.log')).open('w') as out, (O / (tag + '_stderr.log')).open('w') as err:
            proc = subprocess.Popen([sys.executable, '-B', 'experiment.py', name, 'screen', str(p['screen_seed'])], cwd=O, env=os.environ.copy(), stdout=out, stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            while proc.poll() is None:
                save('screen_status.json', {'status': 'running', 'current': name, 'completed': completed, 'failed': failed, 'updated_unix': time.time(), 'seconds': time.time() - started, 'child_pid': proc.pid})
                time.sleep(3)
            if proc.returncode:
                failed.append(name)
                if name == 'baseline':
                    raise RuntimeError('baseline failed; inspect error log')
            else:
                completed.append(name)
        log({'screen_completed': name, 'passed': proc.returncode == 0, 'completed_count': len(completed), 'failed_count': len(failed)})
    results = [read(O / f"screen_{n}_s{p['screen_seed']}_results.json") for n in completed]
    assert len({r['sample_order_sha256'] for r in results}) == 1
    ordinary = [r for r in results if r['config']['family'] == 'implementation' and r['config']['initialization'] == 'default']
    assert all((r['initial_digests'] == ordinary[0]['initial_digests'] for r in ordinary))
    base = [r for r in results if r['name'] == 'baseline'][0]
    repeat = [r for r in results if r['name'] == 'baseline_repeat'][0]
    assert base['final_digests'] == repeat['final_digests'], 'baseline repeat not deterministic'
    save('screen_status.json', {'status': 'completed', 'completed': completed, 'failed': failed, 'seconds': time.time() - started, 'equal_sample_sequence': True, 'same_initialization_for_unchanged_architecture': True, 'baseline_repeat_bitwise_equal': True, 'baseline_repeat_speed_ratio': repeat['samples_per_second'] / base['samples_per_second']})
if __name__ == '__main__':
    try:
        main()
    except BaseException as ex:
        save('screen_pipeline_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
