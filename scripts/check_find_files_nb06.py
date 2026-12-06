import json
from pathlib import Path

BASE_DIR = Path(r"C:\Users\girijanayak\.vscode\AINAK")
nb_path = BASE_DIR / "notebooks/v2_colab/final_verified/06_V2_Complete_AINAK_Demonstration_FINAL.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell3_src = "".join(nb["cells"][3]["source"])

# Check all find_file calls in Cell 3
import re
matches = re.findall(r"find_file\(\[\s*([^\]]+)\]\)", cell3_src, re.DOTALL)
for m in matches:
    paths = [p.strip().strip('"').strip("'") for p in m.split(",") if p.strip()]
    print("find_file paths:", paths)
    found_in_bundle = False
    for p in paths:
        if (BASE_DIR / p).exists():
            print(f"  FOUND in local workspace: {p}")
            break
