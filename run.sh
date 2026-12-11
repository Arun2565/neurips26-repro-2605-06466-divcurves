#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  DRY_RUN=1 "$PYTHON_BIN" "$SCRIPT_DIR/run_repro.py"
  exit 0
fi

"$PYTHON_BIN" -u "$SCRIPT_DIR/run_repro.py" "$@"
