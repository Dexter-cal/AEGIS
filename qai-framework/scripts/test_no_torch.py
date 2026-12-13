"""Find all qai submodules that fail to import without torch."""
import sys
import importlib


class TorchBlocker:
    def find_spec(self, name, path, target=None):
        if name == 'torch' or name.startswith('torch.'):
            raise ImportError('torch blocked for testing')
        return None


sys.meta_path.insert(0, TorchBlocker())

import pkgutil
import qai

failures = []
count = 0
for mod in pkgutil.walk_packages(qai.__path__, prefix='qai.'):
    name = mod.name
    count += 1
    try:
        importlib.import_module(name)
    except ImportError as e:
        failures.append((name, str(e)[:100]))
    except Exception as e:
        failures.append((name, f"{type(e).__name__}: {str(e)[:80]}"))

print(f"Total submodules tested: {count}")
print(f"Failures: {len(failures)}")
for n, e in failures[:30]:
    print(f"  {n}: {e}")
