import json
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell5_src = "".join(nb["cells"][5]["source"])
if "Fs=sr" in cell5_src:
    cell5_src = cell5_src.replace("Fs=sr", "Fs=32000")
    print("[OK] Replaced Fs=sr with Fs=32000 in Cell 5")
else:
    print("[WARN] Fs=sr not found in Cell 5")

nb["cells"][5]["source"] = [cell5_src]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[OK] Notebook 06 Cell 5 patched in place successfully!")
