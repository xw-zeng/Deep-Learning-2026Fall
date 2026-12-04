from project import ROOT as PROJECT_ROOT, read_json, test_ids
import os, sys, pathlib, json, time, hashlib
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['RAYON_NUM_THREADS'] = '4'
R = PROJECT_ROOT
O = pathlib.Path(__file__).resolve().parent
G = O.parent / 'grp_reference_experiment_20261112'
sys.path.insert(0, str(R / 'proposal/foundation/immortal_data'))
from runtime import np, libriichi, loader, extract
import audit

def read(p):
    return read_json(p)

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def save(p, x):
    p = pathlib.Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(tmp, p)

def log(x):
    print(json.dumps(x, ensure_ascii=False), flush=True)
TEST = test_ids()

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = pathlib.Path(os.fsdecode(args[0]))
        if any((p.name.startswith(mid) for mid in TEST)):
            raise PermissionError('sealed test file denied')
        if p.name == 'public_grp.pth':
            raise PermissionError('public GRP prohibited in policy experiment')
sys.addaudithook(guard)

def deadline():
    if (O / 'STOP').exists():
        raise InterruptedError('STOP file requested')
    if 'IMMORTAL_DEADLINE' in os.environ:
        assert time.time() < float(os.environ['IMMORTAL_DEADLINE']), 'runtime deadline'
