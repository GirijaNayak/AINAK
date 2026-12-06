import json
import re
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", []))
    print(f"=== Cell {idx} File Path References ===")
    for line in src.splitlines():
        if "find_file" in line or "Path(" in line or ".pt" in line or ".json" in line or ".mp4" in line or ".wav" in line or ".task" in line or ".pth" in line:
            print("  ", line.strip())
