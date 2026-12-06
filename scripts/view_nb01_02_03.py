import json

def inspect_nb(nb_path):
    print("=" * 60)
    print("INSPECTING:", nb_path)
    print("=" * 60)
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"])
            print(f"\n--- Cell {i} ---")
            for line in src.splitlines()[:15]:
                print(line)
            if len(src.splitlines()) > 15:
                print(f"... ({len(src.splitlines()) - 15} more lines)")

inspect_nb(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\01_V2_Expanded_Gesture_Recognition_FINAL.ipynb")
inspect_nb(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\02_V2_Expanded_Object_Detection_FINAL.ipynb")
inspect_nb(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\03_V2_Contextual_Hazard_Detection_FINAL.ipynb")
