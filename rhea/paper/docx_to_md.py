#!/usr/bin/env python
"""Regenerate technical_paper.md from the final Word version of the paper, so that the Markdown, the PDF built from
it (make_pdf.py) and the Word file carry the same text, tables and figure numbering.

usage: python docx_to_md.py [final.docx]        (default: editorial/technical_paper_final_30Nov.docx)
Writes technical_paper.md next to this file, in the Markdown subset that make_pdf.py understands: # / ## / ###
headings, paragraphs on one line, "- " and "1. " lists, pipe tables, a bold table caption before each table, an image
line followed by an italic caption for each figure, and indented code blocks. Figures are referenced as the SVG files
in figures/ (the Word file embeds PNG renderings of the same files). Standard library only.
"""
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "editorial" / "technical_paper_final_30Nov.docx"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"

z = zipfile.ZipFile(SRC)
body = ET.fromstring(z.read("word/document.xml")).find(W + "body")
num = ET.fromstring(z.read("word/numbering.xml"))
fmt_of_abstract = {a.get(W + "abstractNumId"): a.find(f"{W}lvl/{W}numFmt").get(W + "val") for a in num.findall(W + "abstractNum")}
LIST = {n.get(W + "numId"): fmt_of_abstract[n.find(W + "abstractNumId").get(W + "val")] for n in num.findall(W + "num")}


def runs_text(p, code_ok=True):
    """Paragraph text; runs in the code font become `code` spans (adjacent ones merged)."""
    parts = []
    for r in p.iter(W + "r"):
        t = "".join(x.text or "" for x in r.findall(W + "t"))
        if not t:
            continue
        rpr = r.find(W + "rPr")
        is_code = code_ok and rpr is not None and rpr.find(W + "rFonts") is not None and "Consolas" in (rpr.find(W + "rFonts").get(W + "ascii") or "")
        if parts and parts[-1][0] == is_code:
            parts[-1][1] += t
        else:
            parts.append([is_code, t])
    out = ""
    for is_code, t in parts:
        if is_code:
            lead, core, trail = re.match(r"^(\s*)(.*?)(\s*)$", t, re.S).groups()
            out += lead + "`" + core + "`" + trail
        else:
            out += t
    return out.strip()


def style(p):
    s = p.find(f"{W}pPr/{W}pStyle")
    return s.get(W + "val") if s is not None else None


lines, counters, prev_list = [], {}, None
pending_image = None


def blank():
    if lines and lines[-1] != "":
        lines.append("")


for el in body:
    if el.tag == W + "sectPr":
        continue
    if el.tag == W + "tbl":
        rows = [[runs_text(c, code_ok=False).replace("|", "/") for c in tr.findall(W + "tc")] for tr in el.findall(W + "tr")]
        blank()
        lines.append("| " + " | ".join(rows[0]) + " |")
        lines.append("|" + "---|" * len(rows[0]))
        lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        lines.append("")
        prev_list = None
        continue
    st = style(el)
    pic = el.find(f".//{WP}docPr")
    if pic is not None:
        pending_image = "figures/" + pic.get("name").rsplit(".", 1)[0] + ".svg"
        continue
    text = runs_text(el, code_ok=st != "Code")
    if not text:
        continue
    numid = el.find(f"{W}pPr/{W}numPr/{W}numId")
    if numid is not None:
        nid = numid.get(W + "val")
        if prev_list != nid:
            blank()
            counters[nid] = 0
        counters[nid] += 1
        lines.append(("- " if LIST[nid] == "bullet" else "%d. " % counters[nid]) + text)
        prev_list = nid
        continue
    prev_list = None
    blank()
    if st == "Title":
        lines.append("# " + text)
    elif st == "Subtitle":
        lines.append("**" + text.rstrip(".") + ".**")
    elif st == "Heading1":
        lines.append("## " + text)
    elif st == "Heading2":
        lines.append("### " + text)
    elif st == "Code":
        lines += ["    " + l for l in text.split("\n")]
    elif st == "TableCaption":
        lines.append("**" + text + "**")
    elif st == "Caption":
        assert pending_image, text[:60]
        first = text.split(". ", 2)
        alt = ". ".join(first[:2]).rstrip(".") + "."
        lines += ["![%s](%s)" % (alt.replace("[", "(").replace("]", ")"), pending_image), "", "*" + text + "*"]
        pending_image = None
    else:
        lines.append(text)
    lines.append("")
assert pending_image is None

md = "\n".join(lines).rstrip("\n") + "\n"
figs = re.findall(r"\]\((figures/[^)]+)\)", md)
src_ctrl, dst_ctrl = HERE / "editorial" / "figures" / "fig_controls.svg", HERE / "figures" / "fig_controls.svg"
if "figures/fig_controls.svg" in figs:
    shutil.copyfile(src_ctrl, dst_ctrl)
missing = [f for f in figs if not (HERE / f).is_file()]
assert not missing, missing
(HERE / "technical_paper.md").write_text(md, encoding="utf-8", newline="\n")
print("wrote technical_paper.md: %d lines, %d words, %d tables, %d figures (%s)"
      % (md.count("\n"), len(md.split()), len(re.findall(r"^\*\*Table \d+\.", md, re.M)), len(figs), ", ".join(Path(f).name for f in figs)))
