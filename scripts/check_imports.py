from __future__ import annotations

import importlib

modules = ["torch", "yaml", "tqdm", "numpy", "scipy", "matplotlib", "PIL", "sklearn"]

for name in modules:
    module = importlib.import_module(name)
    print(f"{name}={getattr(module, '__version__', 'ok')}", flush=True)

print("IMPORT CHECK OK", flush=True)
