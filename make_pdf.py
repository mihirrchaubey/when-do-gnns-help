"""REPORT.md -> REPORT.pdf (A4). Needs no project packages:

    uv run --no-project --with markdown --with weasyprint python make_pdf.py
"""
from pathlib import Path

import markdown
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 14mm 17mm 13mm; @bottom-center { content: counter(page); font-size: 8pt; } }
body { font-family: 'Liberation Serif', 'DejaVu Serif', serif; font-size: 9pt; line-height: 1.22; }
h1 { font-size: 17pt; margin: 0 0 6pt; } h2 { font-size: 12.5pt; margin: 7pt 0 2pt; }
h2, tr, img { break-inside: avoid; } h2 { break-after: avoid; }
p, ul { margin: 0 0 4pt; } ul, ol { padding-left: 14pt; } li { margin-bottom: 1pt; }
table { border-collapse: collapse; margin: 3pt auto 5pt; font-size: 8.3pt; }
th, td { padding: 1.3pt 7pt; border-bottom: 0.5pt solid #bbb; text-align: left; }
th { border-bottom: 1pt solid #333; }
img { display: block; margin: 2pt auto; width: 96mm; }
code { font-size: 8.5pt; }
"""
body = markdown.markdown(Path("REPORT.md").read_text(), extensions=["tables", "sane_lists"])
html = f"<html lang='en'><head><title>When do graph neural networks help?</title><style>{CSS}</style></head><body>{body}</body></html>"
doc = HTML(string=html, base_url=".").render()
doc.write_pdf("REPORT.pdf")
print("pages:", len(doc.pages))
