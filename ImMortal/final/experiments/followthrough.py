from project import read_json
import ctypes
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'final/runs'
legacy_path = str(ROOT / 'milestone/offline_experiments_20261113')
from process_support import atomic, lock

def read(path):
    return read_json(path)

def busy(p):
    try:
        with lock(p):
            return False
    except RuntimeError:
        return True

def execute(script, args=(), env=None, log='continuation'):
    with (OUT / 'logs' / (log + '.log')).open('ab') as f:
        subprocess.run([sys.executable, '-B', '-u', str(HERE / (script + '.py')), *args], env=env, stdout=f, stderr=f, check=True)
