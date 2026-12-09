#!/usr/bin/env bash
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${MEMT_PYTHON:-$project_root/../.venv/bin/python}" "$project_root/training/flow.py" "$@"
