from __future__ import annotations

import importlib
import sys

modules = ["torch", "yaml", "tqdm", "numpy", "scipy", "matplotlib", "PIL"]

failed = []
for name in modules:
    try:
        module = importlib.import_module(name)
        print(f"{name}={getattr(module, '__version__', 'ok')}", flush=True)
    except ImportError as exc:
        print(f"{name}=MISSING ({exc})", flush=True)
        failed.append(name)


try:
    module = importlib.import_module("sklearn")
    print(f"sklearn={getattr(module, '__version__', 'ok')}", flush=True)
except ImportError as exc:
    print(f"sklearn=MISSING ({exc})", flush=True)

if failed:
    print(f"IMPORT CHECK WARNING: missing={failed}", flush=True)
else:
    print("IMPORT CHECK OK", flush=True)
sys.exit(0)
