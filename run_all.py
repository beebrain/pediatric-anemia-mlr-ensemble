import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    "base_models.py",
    "ensembles.py",
    "baselines.py",
    "cbc_indices.py",
    "feature_importance.py",
    "regularization_ablation.py",
    "newton_raphson.py",
    "figures.py",
    "flow_figures.py",
]


def main():
    start = time.time()
    for script in SCRIPTS:
        t0 = time.time()
        print(f"== {script}", flush=True)
        subprocess.run([sys.executable, "-W", "ignore", str(ROOT / script)], cwd=ROOT, check=True)
        print(f"== {script} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"== all done in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
