import json

with open(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

src4 = "".join(nb["cells"][4]["source"])
print("=== Cell 4 of NB 06 ===")
for i, line in enumerate(src4.splitlines()):
    if any(k in line for k in ["repeat", "gesture", "pose", "audio", "sync", "hazard", "engine", "Contextual"]):
        print(f"{i:3d}: {line}")
