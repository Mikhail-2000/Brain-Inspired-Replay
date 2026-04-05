#!/usr/bin/env bash

set -euo pipefail

VENV_DIR="${1:-.venv}"
PYTHON_BIN="${PYTHON:-python3}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

echo "Environment created in ${VENV_DIR}"
echo "Activate it with: source ${VENV_DIR}/bin/activate"
