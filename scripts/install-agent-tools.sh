#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v harness > /dev/null; then
  echo "harness not found. It is a private tool for our own agents. Install, lint, typecheck and test work without it." >&2
  exit 1
fi

harness sync
harness hooks
harness agents add reviewer three-implementer worker

download=$(mktemp -d)
trap 'rm -rf "$download"' EXIT
git init -q "$download"

awk -F ' *[|] *' '/^[|] `/ { gsub("`", ""); print $2, $4, $5 }' SKILLS.md |
  while read -r skill repository commit; do
    git -C "$download" fetch -q --depth 1 --filter=blob:none "$repository" "$commit"
    git -C "$download" archive "$commit" "skills/$skill" | tar -x
    echo "installed skills/$skill from $repository at $commit"
  done
