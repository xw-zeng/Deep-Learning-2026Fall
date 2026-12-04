from env import *
import subprocess, traceback

def jobs(names, phase, seed):
    for name in names:
        tag = f'{phase}_{name}_s{seed}'
        result = O / (tag + '_results.json')
        if result.exists() and read(result).get('passed'):
            continue
        check()
        started = time.time()
        with (O / (tag + '_stdout.log')).open('w') as out, (O / (tag + '_stderr.log')).open('w') as err:
            proc = subprocess.Popen([sys.executable, '-B', 'experiment.py', name, phase, str(seed)], cwd=O, env=os.environ.copy(), stdout=out, stderr=err, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            while proc.poll() is None:
                save('quality_status.json', {'status': 'running', 'phase': phase, 'run': tag, 'child_pid': proc.pid, 'started_unix': started, 'updated_unix': time.time()})
                time.sleep(3)
            assert proc.returncode == 0, f'{tag} failed; inspect its log'
        save(tag + '_wall_time.json', {'seconds_including_process_startup_validation_checkpoint_and_cleanup': time.time() - started})
        log({'quality_run_completed': tag, 'wall_seconds': time.time() - started})

def result(name, phase='screen', seed=202611122):
    return read(O / f'{phase}_{name}_s{seed}_results.json')

def metrics(r):
    return r['validation'][-1]['mean']

def within(r, b):
    x, y = (metrics(r), metrics(b))
    return x['mse_half'] <= y['mse_half'] * 1.05 and x['cql'] <= y['cql'] + 0.05 and (x['action_accuracy'] >= y['action_accuracy'] - 0.01)

def choose_refinement():
    path = O / 'refinement_selection.json'
    if path.exists():
        return read(path)['names']
    assert read(O / 'screen_status.json')['status'] == 'completed'
    p = read(O / 'protocol.json')
    rr = [result(n) for n in p['configurations'] if (O / f'screen_{n}_s202611122_results.json').exists()]
    by = {r['name']: r for r in rr}
    anchor = by['batch256']
    inits = [by[n] for n in ('kaiming_normal', 'zero_last_conv') if n in by]
    initialization = min(inits, key=lambda r: metrics(r)['total_loss'])['name']
    architecture = [r for r in rr if r['config']['family'] == 'architecture' and r['samples_per_second'] >= anchor['samples_per_second'] * 1.1]
    if len(architecture) < 2:
        architecture = [r for r in rr if r['config']['family'] == 'architecture']
    best_quality = min(architecture, key=lambda r: metrics(r)['total_loss'])
    near = [r for r in architecture if r['name'] != best_quality['name'] and metrics(r)['cql'] <= metrics(best_quality)['cql'] + 0.15]
    if not near:
        near = [r for r in architecture if r['name'] != best_quality['name']]
    best_speed = max(near, key=lambda r: r['samples_per_second'])
    names = ['baseline', 'batch512_linear_lr', 'fused_adamw', initialization, best_quality['name'], best_speed['name']]
    others = [r for r in rr if r['name'] not in names and r['name'] != 'baseline_repeat' and (r['config']['family'] == 'implementation') and (r['samples_per_second'] >= by['baseline']['samples_per_second'] * 1.1)]
    names.append(min(others, key=lambda r: metrics(r)['total_loss'])['name'])
    cfg = p['configurations']
    follow = {'batch512_bn': {**cfg['batch512_linear_lr'], 'bn_samplewise': True}, 'batch1024_linear_lr': {**cfg['batch1024'], 'lr': 0.0008}, 'batch1024_bn': {**cfg['batch1024'], 'lr': 0.0008, 'bn_samplewise': True}}
    save('followup_configurations.json', {'configurations': follow, 'reason': 'Exploratory BN averaging-time-scale hypothesis; see BN_FOLLOWUP.md', 'created_unix': time.time()})
    names += list(follow)
    save(path.name, {'names': names, 'basis': 'same frozen screening cohort; include large-batch LR adaptation and fused optimizer; best initialization; an architecture selected for quality and another for speed; one further strongest prediction-quality recipe among faster candidates; three separately documented BN follow-ups', 'samples_each': 131072, 'from_scratch': True, 'confirmation50_not_read': True, 'selected_unix': time.time()})
    return names

def choose_combinations():
    if (O / 'derived_configurations.json').exists():
        return
    names = read(O / 'refinement_selection.json')['names']
    rr = [result(n, 'refine') for n in names]
    base = next((r for r in rr if r['name'] == 'baseline'))
    impl = [r for r in rr if r['config']['family'] == 'implementation' and within(r, base)]
    best = min(impl, key=lambda r: r['training_seconds'])
    cfg = dict(best['config'])
    parents = [best['name']]
    anchor = result('batch256')
    loaders = [result(n) for n in ('batch256', 'prefetch', 'prefetch_pinned')]
    safe = [r for r in loaders if r['final_digests'] == anchor['final_digests']]
    dl = max(safe, key=lambda r: r['samples_per_second'])
    if dl['samples_per_second'] > anchor['samples_per_second'] * 1.05:
        cfg['loader'] = dl['config']['loader']
        parents.append(dl['name'])
    fused = result('fused_adamw')
    if cfg['optimizer'] == 'adamw' and fused['samples_per_second'] > anchor['samples_per_second'] * 1.05 and within(fused, anchor):
        cfg['optimizer'] = 'fused_adamw'
        parents.append('fused_adamw')
    bf = result('bf16')
    if bf['samples_per_second'] > anchor['samples_per_second'] * 1.05 and within(bf, anchor):
        cfg['precision'] = 'bf16'
        parents.append('bf16')
    architectures = [r for r in rr if r['config']['family'] == 'architecture']
    qualified = [r for r in architectures if within(r, base)]
    arch = min(qualified, key=lambda r: r['training_seconds']) if qualified else min(architectures, key=lambda r: metrics(r)['total_loss'])
    structural = {k: v for k, v in arch['config'].items() if k in ('depth', 'channels', 'block', 'attention_every', 'stochastic_depth')}
    combined = {**cfg, **structural, 'family': 'architecture'}
    save('derived_configurations.json', {'configurations': {'combined_impl': cfg, 'combined_arch': combined}, 'implementation_parents': parents, 'architecture_parent': arch['name'], 'architecture_already_within_prediction_tolerances': bool(qualified), 'selection_uses': 'screen50 only', 'confirmation50_not_read': True, 'created_unix': time.time()})

def confirm():
    p = read(O / 'protocol.json')
    names = ['baseline', 'combined_impl', 'combined_arch']
    selection = {'names': names, 'seeds': p['confirmation_seeds'], 'samples_each': p['phase_samples']['confirm'], 'derived_configurations_sha256': sha(O / 'derived_configurations.json'), 'selection_frozen_unix': time.time(), 'confirmation50_not_read_at_selection': True, 'refine_prediction_tolerances': {n: within(result(n, 'refine'), result('baseline', 'refine')) for n in names}}
    if not (O / 'confirmation_selection.json').exists():
        save('confirmation_selection.json', selection)
    for i, s in enumerate(p['confirmation_seeds']):
        jobs(names if i == 0 else list(reversed(names)), 'confirm', s)
    save('quality_status.json', {'status': 'confirmation_training_completed', 'updated_unix': time.time()})
if __name__ == '__main__':
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 4 * 3600)
    try:
        command = sys.argv[1]
        if command == 'refine':
            jobs(choose_refinement(), 'refine', 202611122)
            save('quality_status.json', {'status': 'refinement_completed', 'updated_unix': time.time()})
        elif command == 'combine':
            choose_combinations()
            jobs(['combined_impl', 'combined_arch'], 'refine', 202611122)
            save('quality_status.json', {'status': 'combination_refinement_completed', 'updated_unix': time.time()})
        elif command == 'confirm':
            confirm()
    except BaseException as ex:
        save('quality_pipeline_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
