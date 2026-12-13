#!/usr/bin/env bash
# Sync the AEGIS working state into the clean export repo and push to GitHub.
# Token is NEVER stored here: export AEGIS_GITHUB_TOKEN=<github PAT> before running.
# Usage: AEGIS_GITHUB_TOKEN=ghp_xxx bash /home/z/my-project/scripts/push_aegis.sh
set -euo pipefail

TOKEN="${AEGIS_GITHUB_TOKEN:?export AEGIS_GITHUB_TOKEN=<github PAT> first}"
ROOT=/home/z/my-project
STAGE=$ROOT/aegis-repo

mkdir -p "$STAGE"

# Refresh the export (never touches the parent repo's own history, which holds .env)
if command -v rsync >/dev/null 2>&1; then
  rsync -a --delete --exclude '__pycache__' "$ROOT/aegis/" "$STAGE/aegis/"
  rsync -a --delete --exclude '.git' --exclude '__pycache__' --exclude '/aegis' \
        "$ROOT/qai-framework/" "$STAGE/qai-framework/"
else
  rm -rf "$STAGE/aegis" "$STAGE/qai-framework"
  cp -r "$ROOT/aegis" "$STAGE/aegis"
  mkdir -p "$STAGE/qai-framework"
  cp -r "$ROOT/qai-framework/." "$STAGE/qai-framework/"
  rm -rf "$STAGE/qai-framework/.git" "$STAGE/qai-framework/aegis"
fi

# The sandbox filesystem flip-flops file contents (see aegis/BUGS.md observation):
# pin the BUG-001 fix from the verified git object store, never trust the worktree copy.
cd "$ROOT/qai-framework"
git show HEAD:qai/benchmark_suite.py > "$STAGE/qai-framework/qai/benchmark_suite.py"
if grep -q 'codeatch.end()' "$STAGE/qai-framework/qai/benchmark_suite.py"; then
  echo "FATAL: pinned framework file still corrupted - do not push" >&2
  exit 1
fi

cd "$STAGE"
if [ ! -d .git ]; then
  git init -b main >/dev/null
  git config core.fileMode false
  git config user.name "Dexter-cal"
  git config user.email "Dexter-cal@users.noreply.github.com"
fi
git add -A
if git diff --cached --quiet; then
  echo "nothing new to commit"
else
  git commit -q -m "AEGIS sync $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
fi
git push -q "https://x-access-token:${TOKEN}@github.com/Dexter-cal/AEGIS.git" main
echo "PUSHED -> https://github.com/Dexter-cal/AEGIS"
