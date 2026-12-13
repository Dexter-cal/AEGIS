#!/bin/sh
# Produce a deterministic failure-set file for the full test suite.
# Usage: sh run_failures.sh <outfile>
cd /home/z/my-project/tests || exit 1
python3 -m unittest discover -s . 2>&1 | grep -E "^(FAIL|ERROR): " | sort > "$1"
echo "--- summary for $1 ---"
tail -3 /dev/null
python3 - "$1" <<'EOF'
import sys
lines = [l.strip() for l in open(sys.argv[1]) if l.strip()]
print(f"{len(lines)} failures/errors recorded in {sys.argv[1]}")
EOF
