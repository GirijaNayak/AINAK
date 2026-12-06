import json
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx in [6, 8]:
    print(f"=== Cell {idx} ===")
    src = "".join(nb["cells"][idx]["source"])
    for i, line in enumerate(src.splitlines()):
        print(f"{i+1:3d}: {line}")
    print()
