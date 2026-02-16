#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${GRADIO_HOST:-127.0.0.1}"
PORT="${GRADIO_PORT:-7861}"

ARGS=(
  --server-name "${HOST}"
  --server-port "${PORT}"
)

if [[ "${GRADIO_INBROWSER:-1}" == "1" ]]; then
  ARGS+=(--inbrowser)
fi

if [[ "${GRADIO_SHARE:-0}" == "1" ]]; then
  ARGS+=(--share)
fi

exec "${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/app.py" "${ARGS[@]}"
