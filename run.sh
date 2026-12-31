#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for tool in python3 verilator make c++ curl; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md."; exit 1; }
done
if [[ ! -x .venv/bin/python3 ]]; then python3 -m venv .venv; fi
source .venv/bin/activate
python3 -c 'import numpy' 2>/dev/null || python3 -m pip install 'numpy>=1.26,<3'
export STEPS="${STEPS:-512}"
export OPENBLAS_NUM_THREADS=1
{
  uname -sm
  verilator --version
  python3 -c 'import numpy,sys; print(sys.version,numpy.__version__)'
  make test
  make full
} 2>&1 | tee local-results.log
