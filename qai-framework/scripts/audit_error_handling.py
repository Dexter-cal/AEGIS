#!/usr/bin/env python3
"""Measure error-handling consistency across the qai codebase.

Counts:
  1. Raw exceptions (raise ValueError/RuntimeError/etc. WITHOUT [WHAT])
  2. [WHAT]/[WHY]/[FIX] format exceptions
  3. Bare `except:` clauses (should be 0 after v1.8.18)
  4. `except Exception: pass` (swallowed errors)
  5. `except Exception:` without re-raise (broad catch)

Run:
    python scripts/audit_error_handling.py
"""
import os
import re
import sys
from pathlib import Path
from collections import defaultdict


def audit(root: str):
    root = Path(root)
    stats = {
        "raw_exceptions": 0,
        "what_format": 0,
        "bare_except": 0,
        "except_pass": 0,
        "except_exception": 0,
        "except_exception_reraise": 0,
    }
    raw_by_file = defaultdict(int)
    bare_by_file = defaultdict(int)

    for py in root.rglob("*.py"):
        rel = str(py.relative_to(root))
        try:
            text = py.read_text(encoding="utf-8")
        except Exception:
            continue

        lines = text.split("\n")
        for i, line in enumerate(lines):
            # Bare except:
            if re.search(r"^\s*except\s*:", line):
                stats["bare_except"] += 1
                bare_by_file[rel] += 1

            # except Exception: (broad catch)
            if re.search(r"^\s*except\s+Exception\s*:", line):
                stats["except_exception"] += 1
                # Check if next non-empty line re-raises
                for j in range(i + 1, min(i + 5, len(lines))):
                    nxt = lines[j].strip()
                    if not nxt:
                        continue
                    if "raise" in nxt:
                        stats["except_exception_reraise"] += 1
                    break

            # except ...: pass (swallowed)
            if re.search(r"^\s*except.*:\s*$", line) or re.search(r"^\s*except.*:", line):
                # Check if the body is just `pass`
                stripped = line.strip()
                if stripped.endswith(":"):
                    for j in range(i + 1, min(i + 3, len(lines))):
                        body = lines[j].strip()
                        if not body:
                            continue
                        if body == "pass":
                            stats["except_pass"] += 1
                        break

            # Raw exceptions (raise X without [WHAT])
            m = re.search(r"raise\s+(ValueError|RuntimeError|TypeError|Exception|NotImplementedError|IOError|OSError|KeyError|AttributeError)", line)
            if m and "[WHAT]" not in line and "[WHAT]" not in (lines[i - 1] if i > 0 else ""):
                # Check if [WHAT] is in the next few lines (multi-line raise)
                has_what = False
                for j in range(i, min(i + 5, len(lines))):
                    if "[WHAT]" in lines[j]:
                        has_what = True
                        break
                if not has_what:
                    stats["raw_exceptions"] += 1
                    raw_by_file[rel] += 1

            # [WHAT] format
            if "[WHAT]" in line:
                stats["what_format"] += 1

    return stats, raw_by_file, bare_by_file


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "qai"
    stats, raw_by_file, bare_by_file = audit(root)

    total = stats["raw_exceptions"] + stats["what_format"]
    pct = (stats["what_format"] / total * 100) if total > 0 else 0

    print(f"qai error-handling audit: {root}/")
    print(f"=" * 60)
    print(f"  [WHAT]/[WHY]/[FIX] format exceptions:  {stats['what_format']:>5}")
    print(f"  Raw exceptions (no [WHAT]):            {stats['raw_exceptions']:>5}")
    print(f"  Coverage:                              {pct:>5.1f}%")
    print(f"")
    print(f"  Bare 'except:' clauses:                {stats['bare_except']:>5}  (should be 0)")
    print(f"  'except Exception: pass' (swallowed):  {stats['except_pass']:>5}")
    print(f"  'except Exception:' (broad catch):     {stats['except_exception']:>5}")
    print(f"    ...of which re-raise:                 {stats['except_exception_reraise']:>5}")
    print(f"")

    if raw_by_file:
        print(f"Top 10 files with raw exceptions:")
        for f, n in sorted(raw_by_file.items(), key=lambda x: -x[1])[:10]:
            print(f"  {n:>4}  {f}")

    if bare_by_file:
        print(f"\nFiles with bare 'except:' (must fix):")
        for f, n in sorted(bare_by_file.items(), key=lambda x: -x[1]):
            print(f"  {n:>4}  {f}")


if __name__ == "__main__":
    main()
