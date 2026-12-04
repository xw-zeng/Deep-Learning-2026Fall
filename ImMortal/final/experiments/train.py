from queue_runtime import *
from data import Feed, stream_state, restore_stream
from architectures import build as goal_build
from base_architectures import build as base_build, optimizer
from objectives import configure, loss, active_goals
from experiment import transfer
import math, shutil, traceback

def build(arm, seed):
    return (base_build if arm == 'A' else goal_build)(PLAN['config'], seed)

def update(models, opt, scaler, batch, phase_step, phase_samples, peak_lr):
    n = phase_step * PLAN['config']['batch']
    warm = min(32768, phase_samples // 8)
    lr = peak_lr * n / warm if n <= warm else peak_lr * (0.1 + 0.9 * (1 + math.cos(math.pi * (n - warm) / (phase_samples - warm))) / 2)
    for g in opt.param_groups:
        g['lr'] = lr
    b = transfer(batch)
    opt.zero_grad(set_to_none=True)
    value, terms, _ = loss(models, b, PLAN['config']['precision'])
    assert torch.isfinite(value)
    scaler.scale(value).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_([p for m in models.values() for p in m.parameters()], float('inf'))
    assert torch.isfinite(norm)
    oldscale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize()
    assert scaler.get_scale() >= oldscale, 'AMP skipped update: stop for inspection'
    t = terms.detach().cpu().tolist()
    return {'phase_step': phase_step, 'lr': lr, 'loss': float(value.detach()), 'mse_half': t[0], 'weighted_cql': t[1], 'aux_ce': t[2], 'gradient_norm': float(norm), 'per_goal': {str(g): {'mse_half': t[3 + i], 'weighted_cql': t[3 + len(active_goals()) + i]} for i, g in enumerate(active_goals())}}

def load_checkpoint(path, job):
    s = torch.load(path, map_location='cpu', weights_only=True)
    assert s['job'] == job and s['plan_sha256'] == sha(O / 'plan.json') and (s['sources_sha256'] == sha(O / 'execution_sources.json'))
    assert s['samples'] == s['start_samples'] + s['phase_step'] * 512 and s['stream']['consumed'] == s['samples']
    return s

def train(job):
    configure(job['arm'])
    root = job_dir(job)
    root.mkdir(parents=True, exist_ok=True)
    trace = root / 'trace.jsonl'
    cfg = PLAN['config']
    bs = cfg['batch']
    end = 2048 + (UNIT if job['budget'] > 1 else 0) if job.get('selftest') else job['budget'] * UNIT
    model = build(job['arm'], job['seed'])
    opt, scaler = optimizer(model, cfg, 10 ** 9)
    feed = Feed(bs, 'native')
    anchor = anchor_path(job['arm'], job['budget'], job['seed'])
    chain = initial_chain()
    phase_step = 0
    start = 0
    train_s = 0.0
    check_s = 0.0
    replay_s = 0.0
    stalls = []
    old_by = {}
    resume = None
    initial = {k: c.digest(m) for k, m in model.items()}
    latest = root / 'recovery_latest.pth'
    previous = root / 'recovery_previous.pth'
    candidates = [x for x in (latest, previous) if x.exists()]
    state = None
    if candidates:
        snap = root / 'interruptions' / str(time.time_ns())
        snap.mkdir(parents=True)
        for p in (*candidates, trace):
            if p.exists():
                shutil.copy2(p, snap / p.name)
        for cp in candidates:
            try:
                state = load_checkpoint(cp, job)
                resume = {'checkpoint': str(cp), 'sha256': sha(cp), 'preserved_at': str(snap)}
                break
            except Exception as e:
                event('checkpoint_rejected', job=job['id'], path=str(cp), error=repr(e))
        assert state is not None, 'No valid full-state recovery checkpoint'
        phase_step = state['phase_step']
        start = state['start_samples']
        train_s = state['training_seconds']
        check_s = state['checkpoint_seconds']
        stalls = state['timing_stalls']
        chain = state['chain']
        initial = state['initial_digests']
        restore_stream(feed, state['stream'])
        lines = trace.read_text(encoding='utf8').splitlines() if trace.exists() else []
        rows = []
        for i, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                assert i == len(lines) - 1
        old_by = {r['phase_step']: r for r in rows if r['phase_step'] > phase_step}
        keep = [r for r in rows if r['phase_step'] <= phase_step]
        assert len(keep) == phase_step and [r['phase_step'] for r in keep] == list(range(1, phase_step + 1))
        trace.write_text(''.join((json.dumps(r) + '\n' for r in keep)), encoding='utf8')
    elif anchor is not None:
        state = torch.load(anchor, map_location='cpu', weights_only=True)
        start = state['samples']
        initial = {k: c.digest(m) for k, m in model.items()}
        if 'stream' in state:
            restore_stream(feed, state['stream'])
            chain = state['chain']
        else:
            t = time.perf_counter()
            oldhash = hashlib.sha256()
            for replay_step in range(start // bs):
                b = feed.next()
                oldhash.update(b['ids'].tobytes())
                chain = next_chain(chain, b['ids'])
                if replay_step % 128 == 0:
                    atomic(root / 'progress.json', {'job': job, 'stage': 'legacy_data_cursor_reconstruction_no_optimizer_updates', 'replayed_samples': (replay_step + 1) * bs, 'target_samples': start, 'unix': time.time()})
            assert oldhash.hexdigest() == state['sample_hash'] and b['cursor'] == state['data_cursor']
            replay_s = time.perf_counter() - t
        assert start == {2: 1, 4: 2, 8: 4, 16: 8}[job['budget']] * UNIT
    else:
        assert not trace.exists() or trace.stat().st_size == 0, 'Trace exists without recovery state'
    if state is not None:
        for k, m in model.items():
            m.load_state_dict(state[k])
            m.train()
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        c.restore_rng(state['rng'])
        if not resume:
            initial = {k: c.digest(m) for k, m in model.items()}
            ss = scaler.state_dict()
            ss['growth_interval'] = 10 ** 9
            scaler.load_state_dict(ss)
        del state
    total = end - start
    steps = total // bs
    peak = cfg['lr'] if start == 0 else PLAN['continuation_peak_lr']
    verified = 0
    last_cp = phase_step
    last_cp_time = time.monotonic()
    started = time.time()

    def checkpoint(final=False):
        nonlocal check_s, last_cp, last_cp_time
        t = time.perf_counter()
        s = {**{k: m.state_dict() for k, m in model.items()}, 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'rng': c.rng_state(), 'stream': stream_state(feed), 'chain': chain, 'samples': start + phase_step * bs, 'start_samples': start, 'phase_step': phase_step, 'job': job, 'config': cfg, 'training_seconds': train_s, 'checkpoint_seconds': check_s, 'timing_stalls': stalls, 'initial_digests': initial, 'plan_sha256': sha(O / 'plan.json'), 'sources_sha256': sha(O / 'execution_sources.json'), 'anchor': str(anchor) if anchor else None, 'anchor_sha256': sha(anchor) if anchor else None}
        if latest.exists():
            shutil.copy2(latest, root / 'previous_pending.pth')
            with (root / 'previous_pending.pth').open('r+b') as durable:
                os.fsync(durable.fileno())
            os.replace(root / 'previous_pending.pth', previous)
        c.save_torch(latest, s)
        with latest.open('r+b') as durable:
            os.fsync(durable.fileno())
        last_cp = phase_step
        last_cp_time = time.monotonic()
        check_s += time.perf_counter() - t
        atomic(root / 'checkpoint.json', {'samples': s['samples'], 'phase_step': phase_step, 'latest_sha256': sha(latest), 'unix': time.time()})
        if final:
            shutil.copy2(latest, root / 'final_pending.pth')
            with (root / 'final_pending.pth').open('r+b') as durable:
                os.fsync(durable.fileno())
            os.replace(root / 'final_pending.pth', root / 'final.pth')
    try:
        with trace.open('a', encoding='utf8') as f:
            if not candidates:
                checkpoint()
            for step in range(phase_step + 1, steps + 1):
                if stopping():
                    f.flush()
                    os.fsync(f.fileno())
                    checkpoint()
                    return 75
                t = time.perf_counter()
                b = feed.next()
                row = update(model, opt, scaler, b, step, total, peak)
                dt = time.perf_counter() - t
                if dt > 10:
                    stalls.append({'phase_step': step, 'seconds': dt, 'reason': 'possible sleep or long system stall; retained in measured time'})
                if step in old_by:
                    assert all((row[k] == old_by[step][k] for k in row)), 'Recovery trajectory mismatch'
                    verified += 1
                train_s += dt
                phase_step = step
                chain = next_chain(chain, b['ids'])
                row.update(samples=start + step * bs, chain=chain, training_seconds=train_s, step_seconds=dt)
                f.write(json.dumps(row) + '\n')
                f.flush()
                if step % 16 == 0:
                    os.fsync(f.fileno())
                    atomic(root / 'progress.json', {'job': job, 'samples': row['samples'], 'target_samples': end, 'training_seconds': train_s, 'unix': time.time()})
                if job.get('selftest_fault') and step == 3 and (not (root / 'fault_fired.json').exists()):
                    os.fsync(f.fileno())
                    atomic(root / 'fault_fired.json', {'deliberate_process_exit_after_step': step})
                    os._exit(86)
                if job.get('selftest') and step == 2 or (step - last_cp) * bs >= PLAN['checkpoint_samples'] or time.monotonic() - last_cp_time >= PLAN['checkpoint_seconds']:
                    os.fsync(f.fileno())
                    checkpoint()
            os.fsync(f.fileno())
            checkpoint(final=True)
        r = {'passed': True, 'job': job, 'samples': end, 'start_samples': start, 'phase_presentations': total, 'phase_optimizer_updates': steps, 'policy_games': len(feed.stream.records), 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20, 'chain': chain, 'stream': stream_state(feed), 'initial_digests': initial, 'final_digests': {k: c.digest(m) for k, m in model.items()}, 'training_seconds': train_s, 'checkpoint_seconds': check_s, 'replay_seconds_this_process': replay_s, 'process_started_unix': started, 'completed_unix': time.time(), 'resume': resume, 'overlap_steps_verified_this_resume': verified, 'timing_stalls': stalls, 'timing_comparable': not stalls, 'timing_note': 'Training data retrieval+transfer+updates. Validation/checkpoint/replay/down-time excluded. Long stalls during a step retained and flagged. Phase-only time; aggregate ancestors separately.', 'checkpoint_sha256': sha(root / 'final.pth'), 'plan_sha256': sha(O / 'plan.json'), 'sources_sha256': sha(O / 'execution_sources.json')}
        atomic(root / 'results.json', r)
        task_done(job, {'artifacts': {str(root / 'results.json'): sha(root / 'results.json'), str(root / 'final.pth'): sha(root / 'final.pth')}})
        event('train_completed', job=job['id'], samples=end)
        return 0
    finally:
        feed.close()
