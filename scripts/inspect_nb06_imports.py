import json
from pathlib import Path
import re

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

print(f"Total cells in Notebook 06: {len(nb['cells'])}\n")

all_imports = set()
for i, cell in enumerate(nb['cells']):
    ctype = cell.get("cell_type")
    src = "".join(cell.get("source", []))
    print(f"--- Cell {i} ({ctype}) ---")
    lines = src.splitlines()
    for l in lines[:12]:
        print("  ", l)
    if len(lines) > 12:
        print(f"   ... [{len(lines)} lines total]")
    print()

    # Find imports
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            all_imports.add(stripped)

print("=" * 80)
print("ALL IMPORTS DETECTED IN NOTEBOOK 06:")
print("=" * 80)
for imp in sorted(all_imports):
    print(" ", imp)
