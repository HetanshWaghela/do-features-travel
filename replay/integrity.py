"""Check the names and exact bytes of the measurement tables."""

import hashlib

from .tables import DATA

MANIFEST = "SHA256SUMS"


def snapshot(data=DATA):
    """Build the sorted, portable SHA-256 manifest without modifying any file."""
    paths = sorted(data.rglob("*.csv"))
    if not paths:
        raise ValueError("No measurement tables found")
    lines = []
    for path in paths:
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(data.resolve())
        ):
            raise ValueError(f"Expected a local file, got {path.name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.relative_to(data).as_posix()}\n")
    return "".join(lines).encode("ascii")


def verify(data=DATA):
    expected = (data / MANIFEST).read_bytes()
    observed = snapshot(data)
    if expected != observed:
        changed = set(expected.splitlines()) ^ set(observed.splitlines())
        names = {line[66:].decode("ascii", errors="replace") for line in changed}
        note = ", ".join(sorted(names)) or "manifest formatting"
        raise ValueError("Changed measurement snapshot: " + note)
    return len(observed.splitlines())
