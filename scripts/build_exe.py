"""Build the Windows x64 single-file app; never launch it or run tests.

Developer setup: Python 3.12 x64 with requirements-build.txt installed.
End users need the EXE and the installed SMAPI read-only bridge, with no Python installation.
"""

import argparse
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
import zipfile

from bundle_manifest import BRIDGE, MANIFEST_NAME, bridge_files, build_inputs, changed_inputs, read_manifest, source_id


VERSION = "1.0.2"


def write_version_file(work):
    numbers = tuple(map(int, VERSION.split(".")))
    numbers += (0,) * (4 - len(numbers))
    fields = {"ProductName": "Prairie King", "ProductVersion": VERSION,
              "FileDescription": "Prairie King Desktop Assistant",
              "FileVersion": ".".join(map(str, numbers)),
              "InternalName": "PrairieKing", "OriginalFilename": "PrairieKing.exe"}
    strings = ",\n".join(f"StringStruct({key!r}, {value!r})" for key, value in fields.items())
    path = work / "windows_version.txt"
    path.write_text(f"""VSVersionInfo(
    ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=63, flags=0,
                      OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
    kids=[StringFileInfo([StringTable('040904B0', [{strings}])]),
          VarFileInfo([VarStruct('Translation', [1033, 1200])])])
""", encoding="utf-8")
    return path


def package_release(root, artifact, model_dir):
    policy = json.loads((model_dir / "policy.json").read_text(encoding="utf-8"))
    weights = model_dir / "policy.npz"
    if (policy.get("format") != "prairieking.numpy_tactical_v3"
            or (policy.get("evaluation") or {}).get("selection") != "same-seed-deathless-v1"
            or policy.get("sha256") != hashlib.sha256(weights.read_bytes()).hexdigest()):
        raise SystemExit("Expected a matching promoted tactical model pair.")
    guide = root / "docs" / "使用说明.txt"
    if not guide.is_file():
        raise SystemExit(f"Missing release guide: {guide}")
    files = {artifact.name: artifact, "使用说明.txt": guide,
             "models/policy.npz": weights,
             "models/policy.json": model_dir / "policy.json",
             **{f"{BRIDGE}/{p.name}": p for p in bridge_files(root)}}
    destination = artifact.parent / f"PrairieKing-v{VERSION}-win-x64.zip"
    staging = root / "build" / "release" / destination.name
    with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, source in files.items():
            bundle.write(source, name)
    with zipfile.ZipFile(staging) as bundle:
        for name, source in files.items():
            with bundle.open(name) as packed, source.open("rb") as original:
                if hashlib.file_digest(packed, "sha256").digest() != hashlib.file_digest(original, "sha256").digest():
                    raise SystemExit(f"Release content changed during packaging: {name}")
    staging.replace(destination)
    print(f"Release: {destination}")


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        help="Also package a release ZIP with this promoted model and the read-only bridge")
    args = parser.parse_args()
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

    bridge = bridge_files(root)
    if not all(p.is_file() for p in bridge) or bridge[0].read_bytes() != (root / "bridge" / BRIDGE / "manifest.json").read_bytes():
        raise SystemExit("Build the matching read-only bridge before packaging.")
    extra = []
    for path in bridge:
        extra.extend(["--add-data", f"{path}:bridge/{BRIDGE}"])
    runtimes = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll")
    for name in runtimes:
        for directory in (Path(sys.base_prefix), Path(sys.base_prefix) / "Library/bin",
                          Path(os.environ["SystemRoot"]) / "System32"):
            if (directory / name).is_file():
                extra.extend(["--add-binary", f"{directory / name}:."])
                break
        else:
            raise SystemExit(f"Missing x64 VC++ runtime: {name}")
    files = build_inputs(root)
    manifest = {"schema": 1, "version": VERSION, "source_id": source_id(files), "files": files,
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
        "--version-file", str(write_version_file(work)),
        "--distpath", str(work / "release"),
        "--paths", str(root / "src"),
        "--workpath", str(root / "build" / "pyinstaller"),
        "--specpath", str(root / "build"),
        "--icon", str(icon),
        "--add-data", f"{root / 'assets' / 'ui'}:assets/ui",
        "--add-data", f"{manifest_path}:.",
        *extra,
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
                 "bridge", "state", "policy", "ballistics", "navigation", "safety",
                 "model_policy", "real_observation", "setup_check", "setup_window"):
        if f"prairieking.{name}" not in modules:
            raise SystemExit(f"The application bundle is missing prairieking.{name}.")
    inspect_python_code(archive, pyz_archive, root)
    for path in bridge:
        key = f"bridge/{BRIDGE}/{path.name}"
        if key not in entries or hashlib.sha256(archive.extract(entries[key])).hexdigest() != files[path.relative_to(root).as_posix()]:
            raise SystemExit(f"Missing or mismatched bundled bridge: {key}")
    names = {key.lower(): value for key, value in entries.items()}
    for name in runtimes:
        if name not in names or not archive.extract(names[name]).startswith(b"MZ"):
            raise SystemExit(f"Missing VC++ runtime in EXE: {name}")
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
    if args.model_dir:
        package_release(root, artifact, args.model_dir)
    print("The application was not launched. The game requires SMAPI and the read-only bridge.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
