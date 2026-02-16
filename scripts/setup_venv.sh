#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

echo "Creating virtual environment with ${PYTHON_BIN}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}" --clear

if [[ "${UPGRADE_PACKAGING_TOOLS:-0}" == "1" ]]; then
  echo "Upgrading packaging tools..."
  "${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
fi

if [[ "${INSTALL_DEPS:-1}" == "1" ]]; then
  echo "Installing dependencies..."
  "${VENV_DIR}/bin/pip" install -r "${ROOT_DIR}/requirements.txt" -r "${ROOT_DIR}/requirements-dev.txt"
fi

echo
echo "Environment ready."
echo "Activate with: source ${VENV_DIR}/bin/activate"

