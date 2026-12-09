#!/bin/bash
# Creates .venv if needed and runs the labs. Usage: bash run_all.sh            (all)
#                                                    bash run_all.sh lab03 lab07 (some)
cd "$(dirname "$0")" || exit 1
mkdir -p logs
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(lab01 lab02 lab03 lab04 lab05 lab06 lab07 lab08 lab09 project)

if [ ! -f .venv/ready ]; then
  echo "== Preparing the Python environment (first run only) =="
  rm -rf .venv
  if command -v python3.11 >/dev/null; then
    python3.11 -m venv .venv && .venv/bin/pip install -q -U pip && .venv/bin/pip install -r requirements.txt > logs/pip.txt 2>&1 && touch .venv/ready
  fi
  if [ ! -f .venv/ready ]; then
    echo "No Python 3.11 with the pinned versions; using $(python3 --version) and the packages already installed."
    rm -rf .venv
    python3 -m venv --system-site-packages .venv && .venv/bin/python - <<'P' && touch .venv/ready
import importlib.util as u, subprocess, sys
need = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "scipy": "scipy", "matplotlib": "matplotlib", "torch": "torch",
        "torchvision": "torchvision", "torchinfo": "torchinfo", "thop": "thop", "onnx": "onnx", "onnxruntime": "onnxruntime",
        "mlflow": "mlflow", "psutil": "psutil", "yaml": "pyyaml", "joblib": "joblib", "certifi": "certifi", "setuptools": "setuptools"}
miss = [p for m, p in need.items() if u.find_spec(m) is None]
if miss:
    print("Installing:", *miss, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *miss])
if u.find_spec("codecarbon") is None:
    subprocess.call([sys.executable, "-m", "pip", "install", "-q", "codecarbon==2.4.2"])
P
  fi
  [ -f .venv/ready ] || { echo "SETUP FAILED"; echo "setup FAILED" > logs/status.txt; exit 1; }
fi
PY="$PWD/.venv/bin/python"
export SSL_CERT_FILE="$($PY -c 'import certifi; print(certifi.where())')" PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
KEEP=""; command -v caffeinate >/dev/null && KEEP="caffeinate -i"
: > logs/status.txt
for s in "${STEPS[@]}"; do
  case $s in lab04) f=lab04/src/pipeline.py;; project) f=project/src/train_baseline.py;; *) f=$s/src/run_$s.py;; esac
  echo "== $s started $(date +%H:%M) =="
  if $KEEP "$PY" $f > logs/$s.txt 2>&1; then r=OK; else r=FAILED; tail -5 logs/$s.txt; fi
  echo "$s $r" | tee -a logs/status.txt
done
echo "ALL DONE" | tee -a logs/status.txt
