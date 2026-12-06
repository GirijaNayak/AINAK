import json

nb_path = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\03_V2_Contextual_Hazard_Detection_FINAL.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i in [2, 3, 4, 5]:
    print(f"\n--- Cell {i} ---")
    print("".join(nb["cells"][i]["source"]))
