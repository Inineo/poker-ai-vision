import subprocess
import sys
import time
from pathlib import Path


def _snapshot_mtimes(root: Path) -> dict[Path, float]:
    return {
        p: p.stat().st_mtime
        for p in root.rglob("*.py")
        if "poker-vision-ai-blueprint" not in p.parts and "__pycache__" not in p.parts
    }


def main() -> int:
    root = Path(__file__).resolve().parent
    mtimes = _snapshot_mtimes(root)
    proc = subprocess.Popen([sys.executable, "main.py"], cwd=root)
    print("[dev_run] Watching *.py for changes. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(0.8)
            current = _snapshot_mtimes(root)
            if current != mtimes:
                mtimes = current
                print("[dev_run] Change detected, restarting main.py...")
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                proc = subprocess.Popen([sys.executable, "main.py"], cwd=root)
            elif proc.poll() is not None:
                return proc.returncode or 0
    except KeyboardInterrupt:
        proc.terminate()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
