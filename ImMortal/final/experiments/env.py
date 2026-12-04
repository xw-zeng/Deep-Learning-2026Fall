"""Runtime used by the final experiment and the milestone model modules."""
from project import read_json, test_ids
import hashlib
import json
import os
import pathlib
import sys
import time
HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parents[1]
ARCHIVE = R / 'milestone'
LEGACY = ARCHIVE / 'offline_experiments_20261113'
G = ARCHIVE / 'grp_reference_experiment_20261112'
OUT = R / 'final/runs'
O = OUT / os.environ.get('IMMORTAL_COHORT', 'expanded')
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', RAYON_NUM_THREADS='4')
sys.path.insert(0, str(R / 'proposal/foundation/immortal_train'))
import common as c
import audit
from model import Brain, DQN, AuxNet, ResBlock, ChannelAttention
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(HERE))
from process_support import atomic, lock
np, torch = (c.np, c.torch)
DATA_SEED = 202611121
PTS = np.array([3.0, 1.5, 0.0, -4.5])

def read(path):
    return read_json(path)

def sha(path):
    with pathlib.Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def check():
    pass

def log(row):
    print(json.dumps(row), flush=True)

def save(path, value):
    atomic(O / path, value)
TEST = test_ids()

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        name = pathlib.Path(os.fsdecode(args[0])).name
        if name in ('public_grp.pth', 'tenhou-houou-2025.tar') or name.split('.')[0] in TEST:
            raise PermissionError('Sealed data or public weights: ' + name)
sys.addaudithook(guard)
