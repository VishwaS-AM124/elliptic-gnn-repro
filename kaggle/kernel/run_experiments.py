"""Run the full Elliptic reproduction (all models, 5 seeds) on a Kaggle T4, then build the report."""
import glob
import os
import shutil
import subprocess
import sys
import time

src = os.path.dirname(glob.glob("/kaggle/input/**/experiments.py", recursive=True)[0])
pkg = "/kaggle/working/pkg/elliptic_repro"
os.makedirs(pkg, exist_ok=True)
for f in glob.glob(os.path.join(src, "*.py")):
    shutil.copy(f, pkg)
subprocess.run("pip install -q torch_geometric 2>&1 | tail -2", shell=True)
subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader; python -c 'import torch, torch_geometric; "
               "print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())'", shell=True)
env = {**os.environ, "PYTHONPATH": "/kaggle/working/pkg", "ELLIPTIC_DATA_DIR": "/kaggle/tmp/elliptic"}
out = "/kaggle/working/results"
t = time.time()
for step in (["run", "--seeds", "5", "--out", out], ["report", "--out", out]):
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "elliptic_repro.experiments", *step], env=env)
    print(f"step {step[0]} rc={p.returncode} after {time.time() - t:.0f}s", flush=True)
shutil.rmtree("/kaggle/working/pkg", ignore_errors=True)
