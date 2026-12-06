import json
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell6_src = "".join(nb["cells"][6]["source"])
if 'gTTS(text=top_announcement, lang="en", slow=False)' in cell6_src:
    cell6_src = cell6_src.replace('gTTS(text=top_announcement, lang="en", slow=False)', 'gTTS(text=top_announcement, lang="en", slow=False, timeout=5.0)')
    print("[OK] Added timeout=5.0 to gTTS in Cell 6")
else:
    print("[WARN] gTTS line not matched in Cell 6")

nb["cells"][6]["source"] = [cell6_src]

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("[OK] Notebook 06 Cell 6 patched in place successfully!")
