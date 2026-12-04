from project import read_json, test_ids
import os, sys, pathlib, json, time, hashlib
sys.dont_write_bytecode = True
os.environ.update(PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', RAYON_NUM_THREADS='4')
O = pathlib.Path(__file__).resolve().parent
R = O.parents[1]
G = O.parent / 'grp_reference_experiment_20261112'
sys.path.insert(0, str(R / 'proposal/foundation/immortal_train'))
import common as c
np, torch = (c.np, c.torch)
sys.path.insert(0, str(R / 'proposal/foundation/immortal_data'))
import audit
from model import Brain, DQN, AuxNet, ResBlock, ChannelAttention
sys.path.insert(0, str(O))

def read(p):
    return read_json(p)

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def save(p, x):
    p = O / p
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf8')
    for attempt in range(100):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)

def log(x):
    print(json.dumps(x), flush=True)
TEST = test_ids()

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        name = pathlib.Path(os.fsdecode(args[0])).name
        if name in ('public_grp.pth', 'tenhou-houou-2025.tar') or any((name.startswith(x) for x in TEST)):
            raise PermissionError('sealed test or external weights denied')
sys.addaudithook(guard)

def check():
    pass
DATA_SEED = 202611121
PTS = np.array([3, 1.5, 0, -4.5])

def offline_guard(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'urllib.Request'):
        raise PermissionError('Offline experiment: network operations are disabled')
sys.addaudithook(offline_guard)
