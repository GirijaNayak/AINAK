import json
import ast
from pathlib import Path

nb_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final_verified\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for idx, cell in enumerate(nb["cells"]):
    if cell.get("cell_type") != "code":
        continue
    src = "".join(cell.get("source", []))
    # Filter magic commands
    code_lines = []
    for l in src.splitlines():
        if l.strip().startswith("!") or l.strip().startswith("%"):
            code_lines.append(f"# {l}")
        else:
            code_lines.append(l)
    code = "\n".join(code_lines)
    try:
        tree = ast.parse(code)
    except SyntaxError as se:
        print(f"Cell {idx} SyntaxError: {se}")
        continue
    
    cell_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                cell_imports.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = ", ".join(a.name for a in node.names)
            cell_imports.append(f"from {mod} import {names}")
    
    print(f"Cell {idx} ({len(cell_imports)} imports):")
    for ci in cell_imports:
        print(f"   {ci}")
