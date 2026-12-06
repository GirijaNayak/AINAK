import json
from pathlib import Path

BASE_DIR = Path(r"C:\Users\girijanayak\.vscode\AINAK")
with open(BASE_DIR / "scripts/build_starter_bundle_v2.py", "r", encoding="utf-8") as f:
    text = f.read()

for i, line in enumerate(text.splitlines()[45:75]):
    print(f"{i+46:3d}: {line}")
