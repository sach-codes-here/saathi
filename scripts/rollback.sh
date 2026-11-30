#!/usr/bin/env bash
# Roll the agent config back to a tagged release and commit it.
#
#   scripts/rollback.sh               # list release tags
#   scripts/rollback.sh saathi-v0.1.0 # restore agents/saathi.yaml from that tag
#
# Releases are tagged when a config ships:  git tag saathi-v<version> && git push --tags
set -euo pipefail

CONFIG="agents/saathi.yaml"
cd "$(git rev-parse --show-toplevel)"

if [ $# -eq 0 ]; then
  git tag --list 'saathi-v*' --sort=-creatordate
  exit 0
fi

TAG="$1"
git rev-parse --verify --quiet "refs/tags/$TAG" >/dev/null || { echo "No such tag: $TAG" >&2; exit 1; }
git diff --quiet -- "$CONFIG" && git diff --cached --quiet -- "$CONFIG" \
  || { echo "$CONFIG has uncommitted changes; commit or stash them first." >&2; exit 1; }

git checkout "$TAG" -- "$CONFIG"
if git diff --cached --quiet -- "$CONFIG"; then
  echo "$CONFIG already matches $TAG."
  exit 0
fi

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
if ! "$PY" -c "from agent.config import load_config; c = load_config('$CONFIG'); print(f'{c.name} v{c.version} loads cleanly')"; then
  git checkout HEAD -- "$CONFIG"
  echo "$CONFIG from $TAG does not load against the current code; nothing changed." >&2
  exit 1
fi
git commit -m "Roll back $CONFIG to $TAG" -- "$CONFIG"
echo "Rolled back to $TAG. Push to deploy; the agent-eval workflow will diff it against main."
