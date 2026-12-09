#!/usr/bin/env bash
# Create the shared virtualenv and install the three components editable.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

target=${1:-install}
exec make "$target"
