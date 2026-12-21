"""Local-only input verification and write-once output helpers."""

import hashlib
import json
from pathlib import Path

PINS = {
    "config.json": "f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17",
    "model.safetensors": "116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1",
}


def require(ok, what):
    if not ok:
        raise RuntimeError(what)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_model(folder):
    folder = Path(folder)
    for name, digest in PINS.items():
        require(sha(folder / name) == digest, "Checkpoint mismatch for " + name)
    return folder


def save(path, obj):
    """Serialize once. A pre-existing destination is an error."""
    text = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":"))
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")
