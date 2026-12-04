from env import O
from project import policy_path

def checkpoint_paths(arm, budget, seed):
    path = policy_path(O.name, arm, budget, seed)
    return (path, path.parent / 'results.json')
