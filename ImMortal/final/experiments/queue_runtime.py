from env import *
from process_support import atomic, lock
import signal, ctypes, threading
PLAN = read(O / 'plan.json')
UNIT = PLAN['unit_samples']
LOCAL_STOP = False

def request_stop(*args):
    global LOCAL_STOP
    LOCAL_STOP = True

def stopping():
    return LOCAL_STOP or (O / 'PAUSE_REQUESTED').exists()

def signals():
    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, 'SIGBREAK'):
        signal.signal(signal.SIGBREAK, request_stop)

def awake():
    return ctypes.windll.kernel32.SetThreadExecutionState(2147483649)

def verify_sources():
    f = read(O / 'execution_sources.json')
    for n, h in f['local'].items():
        assert sha(HERE / n) == h, ('changed source', n)
    for n, h in f['external'].items():
        assert sha(n) == h, ('changed external source', n)

def event(kind, **kw):
    row = {'unix': time.time(), 'kind': kind, **kw}
    with (O / 'events.jsonl').open('a', encoding='utf8') as f:
        f.write(json.dumps(row) + '\n')
        f.flush()
        os.fsync(f.fileno())

def job_dir(job):
    if job.get('selftest'):
        return O / 'selftest' / 'training' / job['id']
    return O / 'runs' / f"{job['arm']}_b{job['budget']}_s{job['seed']}"

def task_done(job, extra=None):
    atomic(O / 'completed' / f"{job['id']}.json", {'passed': True, 'job': job, 'completed_unix': time.time(), 'plan_sha256': sha(O / 'plan.json'), 'sources_sha256': sha(O / 'execution_sources.json'), **(extra or {})})

def completed(job):
    p = O / 'completed' / f"{job['id']}.json"
    if not p.exists():
        return False
    r = read(p)
    assert r['passed'] and r['job'] == job and (r['plan_sha256'] == sha(O / 'plan.json')) and (r['sources_sha256'] == sha(O / 'execution_sources.json'))
    for path, h in r.get('artifacts', {}).items():
        assert sha(path) == h
    return True

def initial_chain():
    return hashlib.sha256(b'CS230-offline-order-chain-v1').hexdigest()

def next_chain(prev, ids):
    return hashlib.sha256(bytes.fromhex(prev) + ids.tobytes()).hexdigest()

def anchor_path(arm, budget, seed):
    prev = {2: 1, 4: 2, 8: 4, 16: 8}.get(budget)
    if prev is None:
        return None
    from paths import checkpoint_paths
    return checkpoint_paths(arm, prev, seed)[0]
