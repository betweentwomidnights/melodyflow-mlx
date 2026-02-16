#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${ROOT_DIR}/melodyflow"
SOURCE_DIR="${MELODYFLOW_SOURCE_DIR:-/Users/kevingriffing/gary/gary-localhost-installer-mac/melodyflow}"

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "Source directory not found: ${SOURCE_DIR}" >&2
  exit 1
fi

echo "Syncing melodyflow baseline from: ${SOURCE_DIR}"
rsync -a \
  --delete \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.DS_Store' \
  "${SOURCE_DIR}/" "${TARGET_DIR}/"

echo "Sync complete: ${TARGET_DIR}"

