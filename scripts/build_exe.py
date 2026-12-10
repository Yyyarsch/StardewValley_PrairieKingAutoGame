"""Build the Windows x64 single-file app; never launch it or run tests.

Developer setup: Python 3.12 x64 with requirements-build.txt installed.
End users need the EXE and the installed SMAPI read-only bridge, with no Python installation.
"""

import hashlib
from datetime import datetime, timezone
import json
import marshal
import os
from pathlib import Path
import re
import struct
import sys
import sysconfig
import types

from bundle_manifest import MANIFEST_NAME, build_inputs, changed_inputs, read_manifest, source_id


def tcl_tk_files():
    """Use DLLs and scripts from one interpreter, never from another PATH entry."""
    prefix = Path(sys.base_prefix)
    layouts = ((prefix / "Library" / "lib", prefix / "Library" / "bin"),
               (prefix / "tcl", prefix / "DLLs"))
    for library, binaries in layouts:
        tcl, tk = library / "tcl8.6", library / "tk8.6"
        tcl_dll, tk_dll = binaries / "tcl86t.dll", binaries / "tk86t.dll"
        if not all(path.is_file() for path in (tcl / "init.tcl", tk / "tk.tcl", tcl_dll, tk_dll)):
            continue
        for script, dll, name in ((tcl / "init.tcl", tcl_dll, "Tcl"), (tk / "tk.tcl", tk_dll, "Tk")):
            match = re.search(r"package require -exact " + name + r"\s+([\d.]+)",
                              script.read_text(encoding="utf-8"))
            if match is None:
                raise SystemExit(f"Cannot determine {name} script version.")
            version = match.group(1)
            binary = dll.read_bytes()
            if version.encode("utf-16le") not in binary and version.encode("ascii") not in binary:
                raise SystemExit(f"{name} DLL does not match its {version} initialization script.")
        return tcl, tk, tcl_dll, tk_dll
    raise SystemExit("Matching Tcl/Tk 8.6 scripts and DLLs were not found in the build interpreter.")


def inspect_tcl_bundle(artifact, tcl, tk, tcl_dll, tk_dll):
    """Inspect archive bytes only; do not run the EXE, Tcl, Tk or the application."""
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(artifact))
    entries = {name.replace("\\", "/"): name for name in archive.toc}
    for name, original in (("_tcl_data/init.tcl", tcl / "init.tcl"),
                           ("_tk_data/tk.tcl", tk / "tk.tcl")):
        if name not in entries or archive.extract(entries[name]) != original.read_bytes():
            raise SystemExit(f"The bundled {name} does not match the selected interpreter.")
    for dll in (tcl_dll, tk_dll):
        def version_record(data):
            offset = data.find(b"\xbd\x04\xef\xfe")
            if offset < 0:
                raise SystemExit(f"Missing Windows version record: {dll.name}")
            return struct.unpack_from("<IIII", data, offset)[2:]
        if version_record(archive.extract(dll.name)) != version_record(dll.read_bytes()):
            raise SystemExit(f"The bundled {dll.name} came from a different Tcl/Tk installation.")
    print("Bundled Tcl/Tk DLL versions and initialization scripts match the build interpreter.")


def inspect_python_code(archive, modules, root):
    """Compare code objects as data; compilation does not execute the app."""
    def normalized(code):
        constants = tuple(normalized(value) if isinstance(value, types.CodeType) else value
                          for value in code.co_consts)
        return code.replace(co_filename="<source>", co_consts=constants)

    def compare(code, source):
        current = compile(source.read_bytes(), str(source), "exec", dont_inherit=True, optimize=0)
        if normalized(code) != normalized(current):
            raise SystemExit(f"Bundled Python code differs from {source.relative_to(root)}; release was not replaced.")

    compare(marshal.loads(archive.extract("main")), root / "main.py")
    checked = 0
    for source in (root / "src" / "prairieking").rglob("*.py"):
        parts = source.relative_to(root / "src").with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if name in modules.toc:
            compare(modules.extract(name), source)
            checked += 1
    print(f"Bundled entry point and {checked} Python modules match current source code.")


def main():
    if os.name != "nt" or sysconfig.get_platform() != "win-amd64":
        raise SystemExit("Build this Windows x64 application on 64-bit Windows.")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 x64 for the supported release build.")

    root = Path(__file__).resolve().parents[1]
    icon = root / "assets" / "ui" / "gamepad.png"
    for resource in (root / "main.py", root / "src" / "prairieking" / "__init__.py",
                     icon, root / "assets"):
        if not resource.exists():
            raise SystemExit(f"Missing release resource: {resource.name}")

    try:
        from PyInstaller.__main__ import run
        import PIL  # PNG-to-ICO conversion is a build-only dependency.
    except ImportError:
        raise SystemExit("Install requirements-build.txt in the build environment first.") from None

    tcl, tk, tcl_dll, tk_dll = tcl_tk_files()
    os.environ["TCL_LIBRARY"] = str(tcl)
    os.environ["TK_LIBRARY"] = str(tk)
    os.environ["PATH"] = str(tcl_dll.parent) + os.pathsep + os.environ.get("PATH", "")

    files = build_inputs(root)
    manifest = {"schema": 1, "source_id": source_id(files), "files": files,
                "built_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version.split()[0]}
    work = root / "build"
    work.mkdir(exist_ok=True)
    manifest_path = work / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")

    # Resources stay at the bundle root; prairieking.resource_path resolves them in
    # both the source tree and the one-file extraction directory.
    run([
        "--onefile", "--windowed", "--noupx", "--noconfirm", "--clean",
        "--name", "PrairieKing",
        "--distpath", str(work / "release"),
        "--paths", str(root / "src"),
        "--workpath", str(root / "build" / "pyinstaller"),
        "--specpath", str(root / "build"),
        "--icon", str(icon),
        "--add-data", f"{root / 'assets' / 'ui'}:assets/ui",
        "--add-data", f"{manifest_path}:.",
        "--add-data", f"{tcl}:_tcl_data",
        "--add-data", f"{tk}:_tk_data",
        "--add-binary", f"{tcl_dll}:.",
        "--add-binary", f"{tk_dll}:.",
        "--exclude-module", "test_core",
        str(root / "main.py"),
    ])
    artifact = work / "release" / "PrairieKing.exe"
    inspect_tcl_bundle(artifact, tcl, tk, tcl_dll, tk_dll)
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(artifact))
    entries = {name.replace("\\", "/"): name for name in archive.toc}
    pyz_name = next(name for name in archive.toc if name.endswith(".pyz"))
    pyz_archive = archive.open_embedded_archive(pyz_name)
    modules = pyz_archive.toc
    if "prairieking" not in modules:
        raise SystemExit("The application bundle is missing the prairieking package.")
    for name in ("floating_panel", "desktop_session", "windows", "controller",
                 "bridge", "state", "policy", "ballistics", "navigation", "safety"):
        if f"prairieking.{name}" not in modules:
            raise SystemExit(f"The application bundle is missing prairieking.{name}.")
    inspect_python_code(archive, pyz_archive, root)
    for resource in (root / "assets" / "ui").rglob("*"):
        if resource.is_file():
            name = resource.relative_to(root).as_posix()
            if name not in entries or archive.extract(entries[name]) != resource.read_bytes():
                raise SystemExit(f"The application bundle has a missing or outdated resource: {name}")
    print("Package modules and source resources are present in the application bundle.")
    if read_manifest(artifact) != manifest:
        raise SystemExit("The EXE contains a different build-input manifest; release was not replaced.")
    changed = changed_inputs(files, build_inputs(root))
    if changed:
        raise SystemExit("Build inputs changed during packaging; release was not replaced:\n" + "\n".join(changed))
    destination = root / "dist" / "PrairieKing.exe"
    destination.parent.mkdir(exist_ok=True)
    artifact.replace(destination)
    artifact = destination
    print(f"Build source ID: {manifest['source_id']}")
    with artifact.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"Built: {artifact}")
    print(f"Size: {artifact.stat().st_size / (1024 * 1024):.1f} MiB")
    print(f"SHA256: {digest}")
    print("The application was not launched. Distribute this EXE by itself.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
