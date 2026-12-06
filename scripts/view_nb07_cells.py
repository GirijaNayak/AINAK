import json

with open(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\07_V1_vs_V2_Comparison_FINAL.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for i in range(len(nb["cells"])):
    print(f"\n--- Cell {i} [{nb['cells'][i]['cell_type']}] ---")
    print("".join(nb["cells"][i]["source"]))
