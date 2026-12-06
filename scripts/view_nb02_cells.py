import json

nb_path = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\02_V2_Expanded_Object_Detection_FINAL.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i in [3, 4, 5, 6, 7, 8, 9]:
    print(f"\n--- Cell {i} ---")
    print("".join(nb["cells"][i]["source"]))
