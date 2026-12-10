"""Start the gamepad and read-only SMAPI observation; input requires explicit yes."""

import sys
import multiprocessing
from pathlib import Path

sys.dont_write_bytecode = True

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    from prairieking.floating_panel import run_panel

    return run_panel()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
