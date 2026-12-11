"""Check or apply the MemT patches to an explicit SGLang source checkout.

The patches are split by responsibility so an operator installs only what they
enable:

  sglang-memt-integration.patch required by retained KV streaming sessions
  sglang-decode-owners.patch  required by the Flash memory decode graph
  sglang-stable-topk.patch    optional: DSV4 indexer stable top-k
  sglang-dsv4-numerics.patch  optional: strict numerics tier

Nothing is applied implicitly: a checkout is named, and each patch is verified
with `git apply --check` before anything is written.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

PATCHES = {
    "lifecycle": "sglang-memt-integration.patch",
    "decode-owners": "sglang-decode-owners.patch",
    "stable-topk": "sglang-stable-topk.patch",
    "dsv4-numerics": "sglang-dsv4-numerics.patch",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument(
        "which",
        nargs="+",
        choices=sorted(PATCHES) + ["all"],
        help="Patch groups to check or apply",
    )
    parser.add_argument("--apply", action="store_true", help="Apply after a check")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    checkout = args.checkout.expanduser().resolve()
    if not (checkout / "python/sglang").is_dir():
        parser.error("checkout must contain python/sglang")

    manifest = json.loads((root / "patches/manifest.json").read_text())
    groups = sorted(PATCHES) if "all" in args.which else list(dict.fromkeys(args.which))
    if "lifecycle" in groups:
        head = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"],
            capture_output=True, text=True,
        )
        if head.returncode or head.stdout.strip() != manifest["base_commit"]:
            parser.error(f"lifecycle requires the pinned checkout {manifest['base_commit']}")
    command = ["git", "-C", str(checkout), "apply"]
    patches = []
    for group in groups:
        path = root / "patches" / PATCHES[group]
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(data).hexdigest()
        if digest != manifest["patch_sha256"][path.name]:
            parser.error(f"{path.name} does not match the manifest")
        patches.append(data)
    # Verify the complete selection together before modifying the checkout.
    data = b"\n".join(patches)
    subprocess.run([*command, "--check", "-"], input=data, check=True)
    if args.apply:
        subprocess.run([*command, "-"], input=data, check=True)
    for group in groups:
        print(f"{PATCHES[group]}: {'applied' if args.apply else 'can be applied'}")


if __name__ == "__main__":
    main()
