import json

with open(r"C:\Users\girijanayak\.vscode\AINAK\notebooks\v2_colab\final\06_V2_Complete_AINAK_Demonstration_FINAL.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

src4 = "".join(nb["cells"][4]["source"])
lines = src4.splitlines()
print("Lines 85-115:")
for i in range(85, min(120, len(lines))):
    print(f"{i:3d}: {lines[i]}")

print("\nLines 170-195:")
for i in range(170, min(195, len(lines))):
    print(f"{i:3d}: {lines[i]}")
