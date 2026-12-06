import json
from pathlib import Path

VERIFIED_DIR = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified")
for nb_file in sorted(VERIFIED_DIR.glob("*.ipynb")):
    with open(nb_file, "r", encoding="utf-8") as f:
        nb = json.load(f)
    print(f"=== {nb_file.name} Cell 1 ===")
    src = "".join(nb["cells"][1]["source"])
    print(src.strip())
    print()
