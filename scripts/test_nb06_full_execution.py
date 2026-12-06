import sys
import json
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Non-blocking backend for headless script execution

PROJECT_ROOT = Path(r"C:\Users\girijanayak\.vscode\AINAK")
nb_path = PROJECT_ROOT / "notebooks/v2_colab/final_verified/06_V2_Complete_AINAK_Demonstration_FINAL.ipynb"

print("=" * 80)
print("  EXECUTING NOTEBOOK 06 CELLS LOCALLY ON CPU")
print("=" * 80)

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Global namespace for execution
exec_ns = {
    "__file__": str(nb_path),
    "PROJECT_ROOT": PROJECT_ROOT,
}

cells_to_run = [1, 2, 3, 4, 5, 6, 8]

for cell_idx in cells_to_run:
    cell = nb["cells"][cell_idx]
    src = "".join(cell.get("source", []))
    print(f"\n>>> Executing Cell {cell_idx} ...")
    
    # Filter magic commands (!pip, %matplotlib, etc.)
    filtered = []
    for line in src.splitlines():
        s = line.strip()
        if s.startswith("!") or s.startswith("%"):
            filtered.append(f"# {line}")
        else:
            filtered.append(line)
    
    code = "\n".join(filtered)
    t0 = time.time()
    try:
        exec(code, exec_ns)
        dt = time.time() - t0
        print(f"[OK] Cell {cell_idx} finished in {dt:.2f}s")
    except Exception as e:
        print(f"[FAIL] Cell {cell_idx} raised {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\n" + "=" * 80)
print("NOTEBOOK 06 COMPLETED LOCAL CPU EXECUTION TEST SUCCESSFULLY!")
print("=" * 80)
