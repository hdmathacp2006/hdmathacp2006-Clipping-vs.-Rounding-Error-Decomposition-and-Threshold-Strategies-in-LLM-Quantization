"""Render the checked Markdown and numerical tables into the submission PDF."""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit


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


def render_html(source_base: str | None = None) -> str:
    import markdown

    report = ROOT / "report/bao_cao.md"
    numbers = (ROOT / "results/bang_bao_cao.md").read_text(encoding="utf-8")
    blocks = dict(re.findall(r"<!-- (\w+) -->\s*(.*?)(?=<!--|\Z)", numbers, flags=re.S))
    source = report.read_text(encoding="utf-8")
    source = re.sub(r"<!-- table:(\w+) -->", lambda match: blocks[match[1]].strip(), source)
    body = markdown.markdown(source, extensions=["tables", "fenced_code"])
    if source_base:
        report_url = urljoin(source_base.rstrip("/") + "/", "report/")

        def portable_link(match: re.Match[str]) -> str:
            target = urlsplit(match[2])
            if target.scheme or target.netloc or not target.path:
                return match[0]
            return f'{match[1]}{urljoin(report_url, match[2])}"'

        body = re.sub(r'(<a\b[^>]*\bhref=")([^"]+)"', portable_link, body)
    base = report.parent.as_uri() + "/"
    return f'<!doctype html><html lang="vi"><meta charset="utf-8"><base href="{base}"><style>{STYLE}</style>{body}</html>'


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the A3 report using a Chromium executable and Markdown.")
    parser.add_argument("--browser", required=True, type=Path)
    parser.add_argument("--source-base", help="Repository tree URL for clickable source links in the PDF")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="a3-report-") as directory:
        work = Path(directory)
        html, pdf = work / "bao_cao.html", work / "bao_cao.pdf"
        html.write_text(render_html(args.source_base), encoding="utf-8")
        subprocess.run(
            [str(args.browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--user-data-dir={work / 'profile'}", f"--print-to-pdf={pdf}", html.as_uri()],
            check=True, capture_output=True, timeout=90,
        )
        (ROOT / "report/bao_cao.pdf").write_bytes(pdf.read_bytes())


if __name__ == "__main__":
    main()
