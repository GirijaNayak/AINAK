import json
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell4_src = "".join(nb["cells"][4]["source"])
for i, line in enumerate(cell4_src.splitlines()[20:80]):
    print(f"{i+21:3d}: {line}")
