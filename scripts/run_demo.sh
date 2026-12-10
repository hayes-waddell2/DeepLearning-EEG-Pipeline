#!/usr/bin/env bash
# scripts/run_demo.sh - full pipeline from raw EDFs to results, on CPU.
#
# Thin wrapper so the documented shell entry point still works. The
# driver is scripts/run_demo.py, which runs the same way from
# PowerShell; keeping one implementation avoids the two drifting apart.
#
#   bash scripts/run_demo.sh
#   bash scripts/run_demo.sh --keep-data

set -euo pipefail

PYTHON="${PYTHON:-python}"
exec "${PYTHON}" "$(dirname "$0")/run_demo.py" "$@"
