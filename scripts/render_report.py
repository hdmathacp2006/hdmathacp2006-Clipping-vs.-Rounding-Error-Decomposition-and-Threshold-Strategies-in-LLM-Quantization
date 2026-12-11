"""Render the checked Markdown and numerical tables into the submission PDF."""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
STYLE = """
@page { size: A4; margin: 15mm 16mm; @bottom-center { content: counter(page); font: 9pt "Segoe UI"; } }
body { color: #17202b; font: 10.5pt/1.38 'Segoe UI', 'Arial', sans-serif; margin: 0; }
h1 { font-size: 23pt; margin: 0 0 5mm; }
h2 { color: #17202b; font-size: 15pt; margin: 5mm 0 2mm; }
h3 { font-size: 12pt; margin: 4mm 0 1.5mm; }
h1, h2, h3 { break-after: avoid; }
p { margin: 0 0 2.4mm; }
a { color: #124a6a; text-decoration: underline; overflow-wrap: anywhere; }
table { width: 100%; border-collapse: collapse; margin: 2mm 0; font-size: 8.9pt; }
td, th { border: 1px solid #abb8c0; text-align: left; padding: 1.5mm; overflow-wrap: anywhere; }
td:nth-child(3) { overflow-wrap: normal; }
th { background: #edf1f4; }
thead { display: table-header-group; }
tr, img { break-inside: avoid; }
img { display: block; margin: 0 auto 2mm; max-width: 100%; max-height: 131mm; }
.compact-figure { max-height: 53mm; }
.page-break { break-before: page; }
"""


def filled_markdown() -> str:
    """bao_cao.md with every ``<!-- table:key -->`` placeholder replaced by its block of bang_bao_cao.md."""
    numbers = (ROOT / "results/bang_bao_cao.md").read_text(encoding="utf-8")
    blocks = dict(re.findall(r"<!-- (\w+) -->\s*(.*?)(?=<!--|\Z)", numbers, flags=re.S))
    source = (ROOT / "report/bao_cao.md").read_text(encoding="utf-8")
    return re.sub(r"<!-- table:(\w+) -->", lambda match: blocks[match[1]].strip(), source)


def render_html() -> str:
    import markdown

    report = ROOT / "report/bao_cao.md"
    body = markdown.markdown(filled_markdown(), extensions=["tables", "fenced_code"])
    base = report.parent.as_uri() + "/"
    return f'<!doctype html><html lang="vi"><meta charset="utf-8"><base href="{base}"><style>{STYLE}</style>{body}</html>'


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the A3 report using a Chromium executable and Markdown.")
    parser.add_argument("--browser", type=Path, help="Chromium/Edge executable; omit to write only bao_cao_full.md")
    args = parser.parse_args()
    (ROOT / "report/bao_cao_full.md").write_text(filled_markdown(), encoding="utf-8")
    if args.browser is None:
        return
    with TemporaryDirectory(prefix="a3-report-") as directory:
        work = Path(directory)
        html, pdf = work / "bao_cao.html", work / "bao_cao.pdf"
        html.write_text(render_html(), encoding="utf-8")
        subprocess.run(
            [str(args.browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--user-data-dir={work / 'profile'}", f"--print-to-pdf={pdf}", html.as_uri()],
            check=True, capture_output=True, timeout=300,
        )
        (ROOT / "report/bao_cao.pdf").write_bytes(pdf.read_bytes())


if __name__ == "__main__":
    main()
