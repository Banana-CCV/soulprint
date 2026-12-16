import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_demo_runs_end_to_end():
    out = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "demo.py"), "--backend", "local"],
                         cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert out.returncode == 0, out.stderr
    for s in ["On-device intent model", "PR-48213", "PR-48377", "reveal refused", "stale", "How to make photographs with sunlight"]:
        assert s in out.stdout
