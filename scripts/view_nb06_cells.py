import json

nb_path = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for i in [2, 3, 4, 5, 6, 7, 8]:
    print(f"\n--- Cell {i} [{nb['cells'][i]['cell_type']}] ---")
    src = "".join(nb["cells"][i]["source"])
    for l in src.splitlines()[:20]:
        print(l)
    if len(src.splitlines()) > 20:
        print(f"... ({len(src.splitlines()) - 20} more lines)")
