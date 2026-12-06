"""
Test script to execute Notebook 06 end-to-end.
"""
import sys, json, os
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Use headless matplotlib backend
import matplotlib
matplotlib.use("Agg")

globs = {
    "__file__": str(nb_path),
    "__name__": "__main__",
}

for i, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") != "code":
        continue
    raw_lines = cell.get("source", [])
    if isinstance(raw_lines, str):
        raw_lines = [raw_lines]
    
    # Filter out bash magic lines like !pip or %load
    filtered_lines = []
    for line in "".join(raw_lines).splitlines():
        if line.strip().startswith("!") or line.strip().startswith("%"):
            continue
        filtered_lines.append(line)
    
    src = "\n".join(filtered_lines).strip()
    if not src:
        print(f"Skipping empty / magic-only Cell {i}")
        continue
        
    print(f"\n--- Executing Cell {i} ---")
    try:
        exec(src, globs)
        print(f"Cell {i} executed successfully.")
    except Exception as e:
        print(f"Error executing Cell {i}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\nALL NOTEBOOK 06 CELLS EXECUTED CLEANLY AND PASSED!")
