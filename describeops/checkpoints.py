"""Run-local recovery. Keys include input and model file metadata."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import tempfile

_root = ContextVar("checkpoint_root", default=None)


@contextmanager
def scope(run_dir):
    token = _root.set(Path(run_dir) / ".checkpoints")
    try:
        yield
    finally:
        _root.reset(token)


def stamp(path):
    path = Path(path).resolve()
    if not path.exists():
        return str(path)
    if path.is_dir():
        return str(path), [stamp(f) for f in sorted(path.iterdir()) if f.is_file()]
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns


def key(kind, *args):
    root = _root.get()
    if root is None:
        return None
    digest = hashlib.sha256(json.dumps(args, default=str).encode()).hexdigest()
    return root / kind / digest


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_text(path):
    if path is not None and path.is_file():
        try:
            value = json.loads(path.read_bytes())
            if isinstance(value, str) and value.strip():
                return value
        except ValueError:
            pass
    return None


def save_text(path, value):
    if path is not None and isinstance(value, str) and value.strip():
        write(path, json.dumps(value).encode())

@contextmanager
def exclusive(folder):
    """An OS lock is released even if the pipeline exits without cleanup."""
    with (folder / ".worker.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another process is working on this run") from exc
        yield
