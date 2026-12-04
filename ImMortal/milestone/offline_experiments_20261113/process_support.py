"""Windows OS-held ownership locks and durable JSON writes."""
import os, pathlib, json, time, msvcrt, contextlib

@contextlib.contextmanager
def lock(path):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f = p.open('a+b')
    f.seek(0, 2)
    if f.tell() == 0:
        f.write(b'0')
        f.flush()
    f.seek(0)
    try:
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        f.close()
        raise RuntimeError('An experiment owner still holds this lock; do not start a duplicate.')
    try:
        yield
    finally:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        f.close()

def atomic(path, value):
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp.' + str(os.getpid()))
    with tmp.open('w', encoding='utf8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    for i in range(100):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if i == 99:
                raise
            time.sleep(0.05)
