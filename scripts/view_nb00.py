import json

nb_path = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\00_V2_Setup_and_Preflight_FINAL.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

print("--- Cell 6 (Discovery & Audit) ---")
print("".join(nb["cells"][6]["source"]))
print("\n--- Cell 8 (Scorecard) ---")
print("".join(nb["cells"][8]["source"]))
