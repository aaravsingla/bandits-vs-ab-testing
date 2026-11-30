"""Render a Markdown file (REPORT.md by default) to an A4 PDF with headless Chrome.

Not part of the experiment pipeline, so it is not in requirements.txt. It needs:
    pip install markdown==3.7
    Google Chrome (or Chromium / Edge) installed

Usage:
    python tools/build_report_pdf.py [REPORT.md] [REPORT.pdf]
Prints the page count, so you can check the 4-page limit.

Math is written as GitHub-style $inline$ and $$display$$ LaTeX. It is shielded from
the Markdown converter and typeset by KaTeX (loaded from cdnjs, so this needs a
network connection).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import html as html_lib

import markdown

ROOT = Path(__file__).resolve().parent.parent

CSS = """
@page { size: A4; margin: 13mm 14mm 13mm 14mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 8.9pt;
       line-height: 1.3; color: #0b0b0b; margin: 0; }
h1 { font-size: 15pt; margin: 0 0 2pt; }
h2 { font-size: 11pt; margin: 8pt 0 2pt; border-bottom: 0.6pt solid #e4e3df; padding-bottom: 1pt; }
h3 { font-size: 9.6pt; margin: 6pt 0 1pt; }
p { margin: 2.5pt 0; }
ul, ol { margin: 2pt 0; padding-left: 13pt; }
li { margin: 0.6pt 0; }
table { border-collapse: collapse; margin: 4pt 0; font-size: 8.2pt; width: 100%; }
th, td { border-bottom: 0.5pt solid #e4e3df; padding: 0.9pt 4pt; text-align: left; }
th { border-bottom: 0.9pt solid #52514e; }
img { display: block; margin: 3pt auto; max-width: 100%; }
p[align=center] { margin: 4pt 0; }
p[align=center] img { display: inline-block; vertical-align: top; margin: 0; }
code { font-size: 8.2pt; }
a { color: #184f95; text-decoration: none; }
.katex { font-size: 1.08em; }
.katex-display { margin: 3pt 0; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; }
table, img, .katex-display { break-inside: avoid; }
"""


def find_chrome() -> str:
    for cand in [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
    ]:
        if cand and Path(cand).exists():
            return cand
    sys.exit("No Chrome/Chromium/Edge found.")


KATEX = "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11"
DISPLAY = re.compile(r"\$\$(.+?)\$\$", re.S)
INLINE = re.compile(r"(?<![\\$])\$(?=\S)([^$\n]+?)(?<=\S)\$(?!\$)")


def shield_math(text: str):
    """Swap math for opaque tokens so Markdown cannot eat _ * or backslashes."""
    store = []

    def keep(display):
        def sub(m):
            store.append((m.group(1), display))
            return f"MATHTOKEN{len(store) - 1}X"
        return sub

    text = DISPLAY.sub(keep(True), text)
    text = INLINE.sub(keep(False), text)
    return text, store


def restore_math(body: str, store) -> str:
    def sub(m):
        tex, display = store[int(m.group(1))]
        tag = "div" if display else "span"
        return f'<{tag} class="tex" data-display="{int(display)}">{html_lib.escape(tex)}</{tag}>'
    return re.sub(r"MATHTOKEN(\d+)X", sub, body)


RENDER_JS = """
document.querySelectorAll('.tex').forEach(el => katex.render(el.textContent, el,
  {displayMode: el.dataset.display === '1', throwOnError: true}));
document.body.dataset.ready = '1';
"""


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "REPORT.md"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "REPORT.pdf"
    text, store = shield_math(src.read_text())
    body = restore_math(markdown.markdown(text, extensions=["tables"]), store)
    # links to repo files would become file:// URIs with a local path: keep only their text
    body = re.sub(r'<a href="(?!https?:|mailto:|#)[^"]*">(.*?)</a>', r"\1", body)
    html = ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<link rel='stylesheet' href='{KATEX}/katex.min.css'>"
            f"<script src='{KATEX}/katex.min.js'></script>"
            f"<style>{CSS}</style></head><body>{body}<script>{RENDER_JS}</script></body></html>")
    # write next to the source so relative image paths resolve
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=src.parent, delete=False) as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        subprocess.run([find_chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=20000",
                        f"--print-to-pdf={out}", tmp.as_uri()],
                       check=True, capture_output=True)
    finally:
        tmp.unlink()
    pages = len(re.findall(rb"/Type\s*/Page[^s]", out.read_bytes()))
    print(f"wrote {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: {pages} pages")


if __name__ == "__main__":
    main()
