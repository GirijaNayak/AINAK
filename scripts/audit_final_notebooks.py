import json
import os
import glob

nb_dir = r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final"
notebooks = sorted(glob.glob(os.path.join(nb_dir, "*_FINAL.ipynb")))

print(f"Found {len(notebooks)} notebooks in {nb_dir}:")
for nb_path in notebooks:
    fname = os.path.basename(nb_path)
    with open(nb_path, "r", encoding="utf-8") as f:
        try:
            nb = json.load(f)
            cells = nb.get("cells", [])
            code_cells = [c for c in cells if c.get("cell_type") == "code"]
            md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
            print(f"\n--- {fname} ---")
            print(f"Total cells: {len(cells)} (Code: {len(code_cells)}, Markdown: {len(md_cells)})")
            
            # Look for key variables / patterns in code cells
            code_text = "\n".join("".join(c.get("source", [])) for c in code_cells)
            for kw in ["preflight_results", "audit_results", "score_detection", "sample_frame", "detections", "CLASSES_V2", "repeat(1, T", "0.082", "0.0932", "hazard_policy"]:
                if kw in code_text:
                    print(f"  [Found keyword]: '{kw}'")
        except Exception as e:
            print(f"Error parsing {fname}: {e}")
