# Contributing to QAI

Thank you for your interest in contributing to QAI! This document covers the
conventions and practices every contributor should follow.

## Error Message Convention: `[WHAT] / [WHY] / [FIX]`

Every exception that originates from qai (not re-raised from a dependency)
must use the three-line format:

```python
raise ValueError(
    "[WHAT] <one-line description of what went wrong>\n"
    "[WHY] <one-line explanation of the cause>\n"
    "[FIX] <one-line actionable suggestion>"
)
```

### Why?

When a user gets an error, they need three pieces of information:
1. **WHAT** happened (the symptom)
2. **WHY** it happened (the root cause)
3. **HOW** to fix it (the actionable next step)

A bare `raise ValueError("invalid input")` gives none of this. The
`[WHAT]/[WHY]/[FIX]` format makes errors self-documenting and searchable.

### Examples

**Good:**
```python
raise ValueError(
    f"[WHAT] Unsupported export format '{fmt}'\n"
    f"[WHY] '{fmt}' is not in the list of supported formats\n"
    f"[FIX] Use one of: {supported_formats()}"
)
```

**Bad:**
```python
raise ValueError(f"Unsupported format: {fmt}")
```

### When to use it

- All `raise ValueError`, `raise TypeError`, `raise RuntimeError` in qai code
- All `raise NotImplementedError` (explain what's missing and how to add it)
- Input validation errors
- Configuration errors

### When NOT to use it

- Re-raising an exception from a dependency (let the original message through)
- Internal assertions that should never fire in production (`assert` is fine)
- `KeyboardInterrupt` and `SystemExit`

## Exception Handling Rules

### No bare `except:`

Bare `except:` catches `KeyboardInterrupt` and `SystemExit`, making Ctrl-C
unreliable. Always use `except Exception:` or a specific exception type.

```python
# Bad
try:
    ...
except:
    pass

# Good
try:
    ...
except (ValueError, TypeError) as e:
    warnings.warn(f"failed: {e}")
```

### No silent `except Exception: pass`

Swallowing exceptions hides bugs. If you must catch and continue, at least
warn:

```python
# Bad
try:
    technique.eval()
except Exception:
    pass  # silent — model stays in train mode, wrong predictions

# Good
try:
    technique.eval()
except Exception as e:
    warnings.warn(f"failed to switch to eval mode: {e}")
```

## Security Conventions

### Pickle

Never use `pickle.load` on untrusted data. Use `qai.load_model(path,
allow_pickle=False)` (the default) which scans the pickle opcodes and rejects
non-allowlisted modules. For untrusted model files, use `qai.load_bundle`
(the `.qmodel` format with HMAC signing).

### SQL

Never use f-string interpolation for SQL. Use parameterized queries
(`cursor.execute("SELECT * FROM t WHERE id = ?", (id_,))`) or
`psycopg.sql.Identifier` for table/column names.

### Code execution

Never `eval()` or `exec()` user-supplied strings. Use the `CodeEvalTool`
AST whitelist for sandboxed execution.

## Testing

### Run the test suite

```bash
# Security regression tests + fuzzers
python -m pytest tests/test_v18_security_correctness.py -v
python scripts/fuzz_v18_security.py
python scripts/fuzz_v18_security_round2.py

# Full suite
python -m pytest tests/ -v
```

### Writing tests

- One test class per feature/fix
- Clear docstring explaining what the test verifies
- Test both the happy path and error paths
- If fixing a bug, add a regression test that would have caught it

## Commit Messages

Use the format:

```
type(scope): summary

Body explaining what changed and why.
```

Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `ci`

Example:
```
fix(federation): _apply_dp_noise crash on empty weights dict

The DP noise function called np.concatenate on an empty list when a
client's weights dict was empty (untrained model). Now skips empty
updates instead of crashing.
```

## Pull Request Checklist

- [ ] All tests pass (`python -m pytest tests/`)
- [ ] Security fuzzers pass (`python scripts/fuzz_v18_security.py`)
- [ ] New exceptions use `[WHAT]/[WHY]/[FIX]` format
- [ ] No bare `except:` clauses
- [ ] No silent `except Exception: pass`
- [ ] Commit messages follow the convention
- [ ] If adding a new file, it's covered by at least one test
