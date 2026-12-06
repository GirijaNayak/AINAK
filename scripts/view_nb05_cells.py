import json

nb_path = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\05_V2_Transformer_and_Multimodal_Fusion_FINAL.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i in range(len(nb["cells"])):
    print(f"\n--- Cell {i} [{nb['cells'][i]['cell_type']}] ---")
    print("".join(nb["cells"][i]["source"]))
