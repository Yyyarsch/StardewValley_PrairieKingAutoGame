"""Build-input fingerprints and archive inspection; never import the application."""

import hashlib
import json
from pathlib import Path
import struct
import zlib


MANIFEST_NAME = "build_manifest.json"
BRIDGE = "PrairieKingStateBridge"


def bridge_files(root):
    directory = root / "build" / "bridge" / BRIDGE
    return (directory / "manifest.json", directory / (BRIDGE + ".dll"))


def build_inputs(root):
    paths = [root / name for name in ("main.py", "launch.pyw", "requirements.txt", "requirements-build.txt")]
    paths.extend((root / "src" / "prairieking").rglob("*.py"))
    paths.extend((root / "scripts").glob("*.py"))
    paths.extend((root / "scripts").glob("*.ps1"))
    paths.extend((root / "scripts").glob("*.iss"))
    paths.extend(bridge_files(root))
    paths.extend(path for path in (root / "bridge").rglob("*")
                 if path.is_file() and path.suffix in (".cs", ".csproj", ".json"))
    paths.extend(path for path in (root / "assets").rglob("*") if path.is_file())
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def source_id(files):
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def changed_inputs(expected, current):
    return sorted(name for name in expected.keys() | current.keys()
                  if expected.get(name) != current.get(name))


def read_manifest(artifact):
    """Read the PyInstaller CArchive as data, without extracting or running it."""
    data = Path(artifact).read_bytes()
    cookie = data.rfind(b"MEI\014\013\012\013\016")
    if cookie < 0 or cookie + 88 > len(data):
        raise ValueError("Not a supported PyInstaller single-file EXE")
    _, size, offset, length, _, _ = struct.unpack_from("!8sIIII64s", data, cookie)
    start = cookie + 88 - size
    position, stop = start + offset, start + offset + length
    if not 0 <= start <= position <= stop <= cookie:
        raise ValueError("Invalid EXE archive boundaries")
    while position < stop:
        entry_size, entry_offset, packed, raw, compressed, _ = struct.unpack_from("!IIIIBc", data, position)
        if entry_size < 18 or position + entry_size > stop:
            raise ValueError("Invalid EXE archive entry")
        name = data[position + 18:position + entry_size].rstrip(b"\0").decode("utf-8").replace("\\", "/")
        if name == MANIFEST_NAME:
            if start + entry_offset + packed > start + offset:
                raise ValueError("Invalid manifest bounds")
            payload = data[start + entry_offset:start + entry_offset + packed]
            payload = zlib.decompress(payload) if compressed else payload
            if len(payload) != raw:
                raise ValueError("Invalid manifest size")
            manifest = json.loads(payload)
            if manifest.get("schema") != 1 or source_id(manifest["files"]) != manifest["source_id"]:
                raise ValueError("Invalid build-input fingerprint")
            return manifest
        position += entry_size
    raise ValueError("This EXE predates build-input fingerprints; rebuild it first")
