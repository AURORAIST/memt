#!/usr/bin/env bash
# Check and apply the MemT patch groups to an explicit SGLang checkout.
# Usage: scripts/apply_sglang_patches.sh [checkout] [group ...]
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
checkout=${1:-"$root/third_party/sglang"}
shift || true

groups=("$@")
if [ ${#groups[@]} -eq 0 ]; then
    groups=(all)
fi

exec "${MEMT_PYTHON:-$root/.venv/bin/python}" \
    "$root/memt/inference/tools/apply_sglang_patch.py" \
    "$checkout" "${groups[@]}" --apply
