"""Publish SFT artifacts on a POSIX disk or a single-writer Runpod global volume."""
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from train import save_json as save_posix_json


@lru_cache(maxsize=1)
def _global_devices():
    mounts = Path("/proc/self/mountinfo")
    if not mounts.is_file():
        return set()
    return {os.makedev(*map(int, row.split()[2].split(":")))
            for row in mounts.read_text().splitlines() if " - fuse.geesefs " in row}


def on_global_volume(directory):
    return directory.stat().st_dev in _global_devices()


def save_json(path, value):
    if not on_global_volume(path.parent):
        return save_posix_json(path, value)
    # Each file has one writer. Finish serialization before opening the object for writing.
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    with path.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def run_lock(directory):
    lock = directory / ".lock"
    if on_global_volume(directory):
        # The mount cannot coordinate writers on different Pods. Serialize processes on this Pod.
        key = hashlib.sha256(os.fsencode(directory.resolve())).hexdigest()
        lock = Path("/tmp") / f"wp-review-sft2-{key}.lock"
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def checkpoint_directory(destination):
    """Readers accept a checkpoint only after all its files have been published."""
    global_volume = on_global_volume(destination.parent)
    marker = "COMPLETE"
    if (destination / marker).exists():
        raise FileExistsError(f"Checkpoint already published: {destination}")
    with tempfile.TemporaryDirectory(dir="/tmp" if global_volume else destination.parent) as tmp:
        pending = Path(tmp)
        yield pending
        if not global_volume:
            (pending / marker).touch()
            pending.rename(destination)
            return
        destination.mkdir(exist_ok=True)
        for src in pending.rglob("*"):
            if src.is_file():
                target = destination / src.relative_to(pending)
                target.parent.mkdir(parents=True, exist_ok=True)
                with src.open("rb") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                    output.flush()
                    os.fsync(output.fileno())
        # A reset during any copy leaves an unmarked directory that can be written again.
        with (destination / marker).open("xb") as receipt:
            os.fsync(receipt.fileno())
