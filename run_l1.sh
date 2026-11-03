#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# --dry-run/--help stay read-only and require only Python's standard library.
exec "${PYTHON_BIN:-python3}" -B run_l1.py "$@"
