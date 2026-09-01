"""Driver: runs each remaining model-zoo check as an ISOLATED subprocess
(fresh memory each time — see _common.py docstring for why) so one
model's memory footprint (or crash) can't affect the next. Logistic
Regression / Decision Tree / Random Forest already completed and saved
via the earlier combined-process run before it was OOM-killed on
XGBoost; this only (re)runs what's still missing.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "run_xgboost.py",
    "run_deep_mlp.py",
    "run_dcn.py",
    "run_wide_deep.py",
    "run_tf_mlp.py",
]


def main():
    for script in SCRIPTS:
        print(f"\n===== {script} =====", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, script], cwd=HERE)
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        print(f"===== {script}: {status} [{time.time()-t0:.0f}s] =====", flush=True)


if __name__ == "__main__":
    main()
