"""Check Python syntax and retained local imports."""
import ast
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = {'numpy', 'torch', 'zstandard', 'matplotlib', 'psutil', 'model', 'engine', 'libriichi', 'lr_scheduler'}

def main():
    files = list(ROOT.rglob('*.py'))
    shared = list((ROOT / 'proposal/foundation').iterdir())
    legacy = ROOT / 'milestone/offline_experiments_20261113'
    errors = []
    for path in files:
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        compile(tree, str(path), 'exec')
        search = [ROOT, path.parent, *shared]
        if path.parent == ROOT / 'final/experiments':
            search.append(legacy)
        for node in ast.walk(tree):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [x.name for x in node.names] if isinstance(node, ast.Import) else []
            for module in modules:
                if not module:
                    continue
                name = module.split('.')[0]
                if name in sys.stdlib_module_names or name in EXTERNAL:
                    continue
                if not any(((directory / (name + '.py')).is_file() for directory in search)):
                    errors.append(f'{path.relative_to(ROOT)} imports missing local module {module}')
    assert not errors, '\n'.join(errors)
    forbidden = {'.pth', '.pt', '.ckpt', '.exe', '.dll', '.pyd', '.zip', '.tar', '.npz'}
    assert not [p for p in ROOT.rglob('*') if p.is_file() and p.suffix in forbidden]
    print(f'Checked {len(files)} Python files and local imports.')
if __name__ == '__main__':
    main()
