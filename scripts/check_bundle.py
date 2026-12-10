"""Check EXE/source alignment using only the standard library; never run the EXE."""

import argparse
from pathlib import Path

from bundle_manifest import build_inputs, changed_inputs, read_manifest


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", nargs="?", type=Path, default=root / "dist" / "PrairieKing.exe")
    args = parser.parse_args()
    try:
        manifest = read_manifest(args.exe)
        changed = changed_inputs(manifest["files"], build_inputs(root))
    except (OSError, ValueError, KeyError) as error:
        print(f"Cannot verify EXE/source alignment: {error}")
        return 2
    print(f"Build source ID: {manifest['source_id']}")
    if changed:
        print("EXE is out of date; changed build inputs:")
        for name in changed:
            print("  " + name)
        return 1
    print("EXE matches all current source, asset, dependency and build-script inputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
