import re
from pathlib import Path

report_path = Path(r"C:\Users\girijanayak\.vscode\AINAK\NOTEBOOK_FINAL_CORRECTION_REPORT.md")
with open(report_path, "r", encoding="utf-8") as f:
    text = f.read()

# Inspect Notebook 06 section
nb06_start = text.find("### Notebook 06:")
print(text[nb06_start:nb06_start + 1500])
