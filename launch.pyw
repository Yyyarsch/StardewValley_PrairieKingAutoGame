"""Source entry for Python on Windows; releases use the standalone EXE."""

import sys
import multiprocessing

sys.dont_write_bytecode = True

from main import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
