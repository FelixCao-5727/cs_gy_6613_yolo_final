"""Disk state shared by the trainer and Training Studio."""

import json
import os
from tempfile import NamedTemporaryFile


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def atomic_write(path, write):
    """Publish a complete file on the same filesystem after flushing it to disk."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        name = temporary.name
        try:
            write(temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            os.replace(name, path)
        finally:
            temporary.close()
            if os.path.exists(name):
                os.unlink(name)


def atomic_json(path, value):
    atomic_write(path, lambda stream: stream.write(json.dumps(value).encode("utf-8")))


def worker_id(process):
    return f"{process.pid}:{process.create_time()}"


def pause_request(directory):
    return directory.parent / "pause-request.json"


def paused_checkpoint(directory):
    return directory / "weights" / "paused.pt"
