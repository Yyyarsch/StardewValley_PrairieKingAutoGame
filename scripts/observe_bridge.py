"""Optional user-run bridge inspection. No keyboard, screenshot, or application launch."""

from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prairieking.bridge import LatestBridge


def main():
    print("Read-only inspection. Close the gamepad first; one bridge client at a time.", flush=True)
    source = LatestBridge().start()
    try:
        while True:
            snapshot, status = source.view()
            if snapshot:
                state = snapshot.state
                print(f"{status}; active={snapshot.active}; phase={snapshot.phase}; battle={snapshot.battle}; "
                      f"player={state.player}; enemies={len(state.enemies)}; coins={len(state.coins)}; "
                      f"read={snapshot.read_ms:.2f}ms; age={(time.monotonic() - state.captured_at) * 1000:.2f}ms", flush=True)
            else:
                print(status, flush=True)
            time.sleep(1)
    finally:
        source.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
