"""Build docs/EXPLANATION.pdf from EXPLANATION.md, with the architecture diagram on its own last page.

Uses markdown-it-py (already in requirements.txt) and Google Chrome in headless mode (macOS path below):
    .venv/bin/python docs/build_pdf.py
It prints the page count; the assignment allows at most four pages.
"""

import re
import subprocess
import sys
from pathlib import Path

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MAX_PAGES = 4

CSS = """
@page { size: A4; margin: 13mm 14mm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 9.6pt; line-height: 1.36; color: #111; }
h1 { font-size: 15pt; margin: 0 0 3px; }
h1 + p { color: #444; margin-bottom: 6px; }
h2 { font-size: 11.4pt; margin: 10px 0 4px; border-bottom: 1px solid #ccc; padding-bottom: 2px; }
p { margin: 3px 0; }
ul, ol { margin: 3px 0 3px 18px; padding: 0; } li { margin: 1px 0; }
table { border-collapse: collapse; width: 100%; margin: 5px 0; font-size: 8.6pt; }
th, td { border: 1px solid #c9d1d9; padding: 3px 5px; vertical-align: top; text-align: left; }
th { background: #eef2f6; }
code { font-size: 8.3pt; background: #f2f2f2; padding: 0 2px; border-radius: 2px; }
.diagram { page-break-before: always; text-align: center; }
.diagram img { width: 100%; }
.diagram p { text-align: center; font-size: 9pt; color: #444; }
"""


def main() -> None:
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render((HERE / "EXPLANATION.md").read_text(encoding="utf-8"))
    diagram = (HERE / "architecture.png").as_uri()
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Deep Research — explanation</title><style>{CSS}</style></head>
<body>{body}
<div class="diagram"><h2>Architecture diagram</h2><img src="{diagram}">
<p>Solid arrows: calls and data. Red dashed: a pending question or send stops the run and returns control to the UI.
Green: the user's reply resumes the same manager with its history.</p></div>
</body></html>"""
    html_path = HERE / "EXPLANATION.html"
    html_path.write_text(html, encoding="utf-8")
    pdf_path = HERE / "EXPLANATION.pdf"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True)
    html_path.unlink()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf_path.read_bytes()))
    print(f"{pdf_path.name}: {pages} pages")
    if pages > MAX_PAGES:
        sys.exit(f"Too long: {pages} pages (maximum {MAX_PAGES}).")


if __name__ == "__main__":
    main()
