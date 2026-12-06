import json
import os
import glob

nb_dir = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final"
notebooks = sorted(glob.glob(os.path.join(nb_dir, "*_FINAL.ipynb")))

for nb_path in notebooks:
    fname = os.path.basename(nb_path)
    print(f"\n==========================================")
    print(f"FILE: {fname}")
    print(f"==========================================")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
        for idx, cell in enumerate(nb.get("cells", [])):
            ctype = cell.get("cell_type")
            src = "".join(cell.get("source", []))
            first_line = src.strip().split("\n")[0] if src.strip() else "(empty)"
            print(f"Cell {idx} [{ctype}]: {first_line[:80]} (Total lines: {len(src.splitlines())})")
