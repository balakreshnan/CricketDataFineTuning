#!/usr/bin/env python
"""Convert technical_paper.md (with its SVG figures) to technical_paper.pdf.

usage: python make_pdf.py            (run from anywhere; paths are relative to this file)
Standard library only. Step 1 converts the Markdown subset used in the paper to technical_paper.html;
step 2 prints that page to PDF with a locally installed Chrome or Edge in headless mode, which keeps the SVG
figures as vector graphics. Nothing is fetched from the network.
"""
import html
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, HTML_OUT, PDF_OUT = HERE / "technical_paper.md", HERE / "technical_paper.html", HERE / "technical_paper.pdf"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]
SINGLE_COLUMN_FIGURES = ("fig7_",)      # drawn for single-column width; shown narrower than the page

CSS = """
@page { size: Letter; margin: 22mm 20mm 22mm 20mm; @bottom-center { content: counter(page); font: 9pt "Times New Roman", serif; } }
html { font: 10.5pt/1.42 "Times New Roman", Times, serif; color: #000; }
body { margin: 0; }
h1 { font-size: 17pt; line-height: 1.2; text-align: center; margin: 0 0 10pt; }
h2 { font-size: 12.5pt; margin: 16pt 0 5pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6.5pt; text-align: justify; hyphens: auto; }
p.meta { text-align: center; }
ul, ol { margin: 0 0 6.5pt; padding-left: 18pt; }
li { margin: 0 0 2.5pt; text-align: justify; }
code { font: 8.8pt Consolas, "Courier New", monospace; }
pre { font: 8.6pt/1.35 Consolas, "Courier New", monospace; margin: 4pt 0 8pt 14pt; white-space: pre-wrap; word-break: break-word; }
blockquote { margin: 6pt 0 10pt; padding: 6pt 9pt; border: 0.6pt solid #888; background: #f4f4f4; font-size: 9.3pt; }
blockquote p { margin: 0; text-align: left; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 10pt; font-size: 8.6pt; line-height: 1.25; break-inside: avoid; }
th, td { border-top: 0.5pt solid #777; border-bottom: 0.5pt solid #777; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { border-top: 1pt solid #000; border-bottom: 0.8pt solid #000; }
tr:last-child td { border-bottom: 1pt solid #000; }
p.tcap { margin: 8pt 0 2pt; text-align: left; break-after: avoid; }
figure { margin: 10pt 0 12pt; break-inside: avoid; text-align: center; }
figure img { width: 100%; height: auto; }
figure.single img { width: 56%; }
figcaption { font-size: 9.2pt; line-height: 1.3; text-align: justify; margin-top: 4pt; }
"""


def inline(text):
    """Inline Markdown to HTML: code spans, bold, italic. The text is HTML-escaped first."""
    parts = re.split(r"(`[^`]*`)", text)
    out = []
    for part in parts:
        if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
            out.append("<code>%s</code>" % html.escape(part[1:-1], quote=False))
            continue
        t = html.escape(part, quote=False)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", t)
        t = t.replace(" -> ", " &rarr; ")
        out.append(t)
    return "".join(out)


def convert(md):
    lines = md.split("\n")
    out, i, n = [], 0, len(lines)

    def is_table(l):
        return l.startswith("|")

    def list_kind(l):
        if re.match(r"^- ", l):
            return "ul"
        if re.match(r"^\d+\. ", l):
            return "ol"
        return None

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = re.match(r"^(#{1,3}) (.*)$", line)
        if m:
            level = len(m.group(1))
            out.append("<h%d>%s</h%d>" % (level, inline(m.group(2)), level))
            i += 1
            continue
        m = re.match(r"^!\[(.*)\]\((.*)\)\s*$", line)
        if m:                                           # figure: image line, then an italic caption line
            src = m.group(2)
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            cap = ""
            if j < n and lines[j].startswith("*Figure"):
                cap_lines = []
                while j < n and lines[j].strip():
                    cap_lines.append(lines[j])
                    j += 1
                cap = " ".join(cap_lines).strip()
                cap = cap[1:-1] if cap.startswith("*") and cap.endswith("*") else cap
                i = j
            else:
                cap = m.group(1)
                i += 1
            cls = ' class="single"' if any(k in src for k in SINGLE_COLUMN_FIGURES) else ""
            cap_html = re.sub(r"^(Figure \d+\.)", r"<strong>\1</strong>", inline(cap))
            out.append('<figure%s><img src="%s" alt=""><figcaption>%s</figcaption></figure>' % (cls, html.escape(src), cap_html))
            continue
        if line.startswith("    "):                    # indented block after a blank line: code
            block = []
            while i < n and (lines[i].startswith("    ") or not lines[i].strip()):
                if not lines[i].strip() and not (i + 1 < n and lines[i + 1].startswith("    ")):
                    break
                block.append(lines[i][4:])
                i += 1
            out.append("<pre>%s</pre>" % html.escape("\n".join(block), quote=False))
            continue
        if line.startswith(">"):
            block = []
            while i < n and lines[i].startswith(">"):
                block.append(lines[i][1:].strip())
                i += 1
            out.append("<blockquote><p>%s</p></blockquote>" % inline(" ".join(block)))
            continue
        if is_table(line):
            rows = []
            while i < n and is_table(lines[i]):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            t = ["<table><thead><tr>%s</tr></thead><tbody>" % "".join("<th>%s</th>" % inline(c) for c in head)]
            for r in body:
                t.append("<tr>%s</tr>" % "".join("<td>%s</td>" % inline(c) for c in r))
            t.append("</tbody></table>")
            out.append("".join(t))
            continue
        kind = list_kind(line)
        if kind:
            items = []
            while i < n and (list_kind(lines[i]) == kind or (lines[i].startswith("  ") and lines[i].strip() and items)):
                if list_kind(lines[i]) == kind:
                    items.append(re.sub(r"^(- |\d+\. )", "", lines[i]))
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            out.append("<%s>%s</%s>" % (kind, "".join("<li>%s</li>" % inline(x) for x in items), kind))
            continue
        para = []
        while i < n and lines[i].strip() and not re.match(r"^(#{1,3} |!\[|>|\|)", lines[i]) and not list_kind(lines[i]):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        cls = ""
        if text.startswith("**Table "):
            cls = ' class="tcap"'
        elif text.startswith(("**Draft technical report", "**Technical report")):
            cls = ' class="meta"'
        out.append("<p%s>%s</p>" % (cls, inline(text)))
    return "\n".join(out)


def main():
    md = SRC.read_text(encoding="utf-8")
    title = re.search(r"^# (.*)$", md, re.M).group(1)
    page = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>%s</title><style>%s</style></head>"
            "<body>%s</body></html>" % (html.escape(title), CSS, convert(md)))
    HTML_OUT.write_text(page, encoding="utf-8", newline="\n")
    browser = next((b for b in BROWSERS if os.path.isfile(b)), None)
    if not browser:
        sys.exit("wrote %s; no Chrome or Edge found to print it to PDF" % HTML_OUT)
    if PDF_OUT.exists():
        PDF_OUT.unlink()
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-to-pdf=%s" % PDF_OUT,
           HTML_OUT.as_uri()]
    subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    if not PDF_OUT.exists():
        sys.exit("the browser did not produce %s" % PDF_OUT)
    print("wrote %s (%d bytes) and %s" % (PDF_OUT, PDF_OUT.stat().st_size, HTML_OUT.name))


if __name__ == "__main__":
    main()
