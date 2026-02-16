#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLX_EXAMPLES_DIR="${ROOT_DIR}/mlx-examples"
MLX_EXAMPLES_REPO="${MLX_EXAMPLES_REPO:-https://github.com/ml-explore/mlx-examples.git}"
MLX_EXAMPLES_SHA="${MLX_EXAMPLES_SHA:-e52c128d113f10546f0fa391f87edcc58d3880cb}"

if [[ ! -d "${MLX_EXAMPLES_DIR}/.git" ]]; then
  echo "Cloning mlx-examples..."
  git clone "${MLX_EXAMPLES_REPO}" "${MLX_EXAMPLES_DIR}"
fi

if [[ "${PIN_DEPS_FETCH:-0}" == "1" ]]; then
  echo "Fetching latest refs for mlx-examples..."
  git -C "${MLX_EXAMPLES_DIR}" fetch --all --tags
fi

echo "Checking out mlx-examples at ${MLX_EXAMPLES_SHA}..."
git -C "${MLX_EXAMPLES_DIR}" checkout "${MLX_EXAMPLES_SHA}"

echo
echo "Pinned dependencies:"
echo "  mlx-examples: $(git -C "${MLX_EXAMPLES_DIR}" rev-parse HEAD)"

