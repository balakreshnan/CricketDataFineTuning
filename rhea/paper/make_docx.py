#!/usr/bin/env python
"""Convert technical_paper.md (with its figures) to an editable Word file, technical_paper.docx.

usage: python make_docx.py          (run from anywhere; paths are relative to this file)
Standard library only. The SVG figures are rendered to PNG (figures/png/) with a locally installed Chrome or Edge
in headless mode, because Word needs a bitmap or a fallback for SVG. The .docx is written directly as a ZIP of
Word XML parts: real headings (Title, Heading 1, Heading 2), real lists, real tables and inline pictures, so
everything can be edited in Word. Nothing is fetched from the network.
"""
import os
import re
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
SRC, OUT = HERE / "technical_paper.md", HERE / "technical_paper.docx"
PNG_DIR = HERE / "figures" / "png"
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"]
SINGLE_COLUMN_FIGURES = ("fig7_",)
TEXT_W = 9360                      # text width in twentieths of a point: Letter with 1-inch margins
EMU_PER_INCH = 914400
SCALE = 3                          # device scale factor for the PNG renders


# ---------------------------------------------------------------- Markdown subset -> blocks
def parse(md):
    lines, blocks, i = md.split("\n"), [], 0
    n = len(lines)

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
            blocks.append(("h", len(m.group(1)), m.group(2)))
            i += 1
            continue
        m = re.match(r"^!\[(.*)\]\((.*)\)\s*$", line)
        if m:
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            cap = m.group(1)
            if j < n and lines[j].startswith("*Figure"):
                cl = []
                while j < n and lines[j].strip():
                    cl.append(lines[j].strip())
                    j += 1
                cap = " ".join(cl)
                cap = cap[1:-1] if cap.startswith("*") and cap.endswith("*") else cap
                i = j
            else:
                i += 1
            blocks.append(("fig", m.group(2), cap))
            continue
        if line.startswith("    "):
            code = []
            while i < n and lines[i].startswith("    "):
                code.append(lines[i][4:])
                i += 1
            blocks.append(("code", code))
            continue
        if line.startswith(">"):
            q = []
            while i < n and lines[i].startswith(">"):
                q.append(lines[i][1:].strip())
                i += 1
            blocks.append(("quote", " ".join(q)))
            continue
        if line.startswith("|"):
            rows = []
            while i < n and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            blocks.append(("table", rows[0], rows[2:]))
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
            blocks.append(("list", kind, items))
            continue
        para = []
        while i < n and lines[i].strip() and not re.match(r"^(#{1,3} |!\[|>|\|)", lines[i]) and not list_kind(lines[i]):
            para.append(lines[i].strip())
            i += 1
        blocks.append(("p", " ".join(para)))
    return blocks


def runs(text):
    """Inline Markdown -> list of (text, bold, italic, code)."""
    out = []
    for part in re.split(r"(`[^`]*`)", text):
        if not part:
            continue
        if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
            out.append((part[1:-1], False, False, True))
            continue
        part = part.replace(" -> ", " \u2192 ")
        for seg in re.split(r"(\*\*.+?\*\*)", part):
            if not seg:
                continue
            if seg.startswith("**") and seg.endswith("**") and len(seg) > 4:
                out.append((seg[2:-2], True, False, False))
                continue
            pos = 0
            for m in re.finditer(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", seg):
                if m.start() > pos:
                    out.append((seg[pos:m.start()], False, False, False))
                out.append((m.group(1), False, True, False))
                pos = m.end()
            if pos < len(seg):
                out.append((seg[pos:], False, False, False))
    return out


# ---------------------------------------------------------------- Word XML helpers
def r_xml(text, bold=False, italic=False, code=False, size=None):
    rpr = ""
    if code:
        rpr += '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>'
    if bold:
        rpr += "<w:b/>"
    if italic:
        rpr += "<w:i/>"
    if code and size is None:
        rpr += '<w:sz w:val="19"/>'
    if size is not None:
        rpr += '<w:sz w:val="%d"/>' % size
    return '<w:r>%s<w:t xml:space="preserve">%s</w:t></w:r>' % ("<w:rPr>%s</w:rPr>" % rpr if rpr else "", escape(text))


def p_xml(text, style=None, ppr="", bold_all=False, size=None):
    body = "".join(r_xml(t, b or bold_all, i, c, size) for t, b, i, c in runs(text))
    st = '<w:pStyle w:val="%s"/>' % style if style else ""
    return "<w:p><w:pPr>%s%s</w:pPr>%s</w:p>" % (st, ppr, body)


def table_xml(head, rows):
    ncol = len(head)
    plain = lambda s: re.sub(r"[*`]", "", s)
    longest = [max(len(plain(r[c])) if c < len(r) else 0 for r in [head] + rows) for c in range(ncol)]
    words = [max((len(w) for r in [head] + rows if c < len(r) for w in plain(r[c]).split()), default=1) for c in range(ncol)]
    weight = [max(min(l, 46), w + 2, 6) for l, w in zip(longest, words)]
    widths = [int(TEXT_W * w / sum(weight)) for w in weight]
    widths[-1] += TEXT_W - sum(widths)
    border = lambda val, sz: ('<w:top w:val="%s" w:sz="%d" w:space="0" w:color="000000"/>' % (val, sz))
    out = ['<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:tblBorders>'
           '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="808080"/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar>'
           '</w:tblPr><w:tblGrid>%s</w:tblGrid>' % (TEXT_W, "".join('<w:gridCol w:w="%d"/>' % w for w in widths))]
    for ri, row in enumerate([head] + rows):
        trpr = "<w:trPr><w:cantSplit/>%s</w:trPr>" % ("<w:tblHeader/>" if ri == 0 else "")
        cells = []
        for c in range(ncol):
            text = row[c] if c < len(row) else ""
            cells.append('<w:tc><w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>%s</w:tc>'
                         % (widths[c], p_xml(text, "TableText", bold_all=(ri == 0))))
        out.append("<w:tr>%s%s</w:tr>" % (trpr, "".join(cells)))
    out.append("</w:tbl>")
    return "".join(out)


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def picture_xml(rid, idx, name, cx, cy):
    return ('<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            '<wp:extent cx="%d" cy="%d"/><wp:docPr id="%d" name="%s"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic><pic:nvPicPr><pic:cNvPr id="%d" name="%s"/><pic:cNvPicPr/></pic:nvPicPr>'
            '<pic:blipFill><a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            '<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
            '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'
            % (cx, cy, idx, escape(name), idx, escape(name), rid, cx, cy))


# ---------------------------------------------------------------- figures: SVG -> PNG
def svg_px(svg_path):
    head = svg_path.read_text(encoding="utf-8")[:2000]
    m = re.search(r'viewBox="([\d.\s-]+)"', head)
    _, _, w, h = (float(x) for x in m.group(1).split())
    return w, h


def render_png(browser, svg_path, png_path):
    w, h = svg_px(svg_path)
    width = 1000
    height = int(round(width * h / w))
    wrapper = png_path.with_suffix(".html")
    wrapper.write_text('<!doctype html><html><body style="margin:0;background:#fff"><img src="%s" style="display:block;width:%dpx;height:%dpx">'
                       '</body></html>' % (svg_path.as_uri(), width, height), encoding="utf-8")
    if png_path.exists():
        png_path.unlink()
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--force-device-scale-factor=%d" % SCALE, "--window-size=%d,%d" % (width, height),
                    "--screenshot=%s" % png_path, wrapper.as_uri()],
                   check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    wrapper.unlink()
    if not png_path.exists():
        sys.exit("could not render %s" % svg_path.name)


# ---------------------------------------------------------------- static parts
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'

STYLES = XML + '''<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/><w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/><w:pPr><w:jc w:val="both"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="200"/><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:sz w:val="34"/><w:szCs w:val="34"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="320" w:after="100"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="80"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="23"/><w:szCs w:val="23"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="160"/><w:jc w:val="center"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="60" w:after="200" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableCaption"><w:name w:val="Table Caption"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="60"/><w:jc w:val="left"/></w:pPr><w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/></w:pPr><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/><w:ind w:left="360"/><w:jc w:val="left"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Note"><w:name w:val="Note"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="808080"/><w:left w:val="single" w:sz="4" w:space="4" w:color="808080"/><w:bottom w:val="single" w:sz="4" w:space="4" w:color="808080"/><w:right w:val="single" w:sz="4" w:space="4" w:color="808080"/></w:pBdr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:before="80" w:after="200"/><w:jc w:val="left"/></w:pPr><w:rPr><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="60"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/><w:pPr><w:spacing w:after="0"/><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="18"/></w:rPr></w:style>
</w:styles>'''

FOOTER = XML + ('<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr>'
                '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
                '<w:r><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>')


def numbering_xml(n_ordered):
    lvl_b = ('<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="\u2022"/><w:lvlJc w:val="left"/>'
             '<w:pPr><w:ind w:left="540" w:hanging="270"/></w:pPr></w:lvl>')
    lvl_n = ('<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/><w:lvlJc w:val="left"/>'
             '<w:pPr><w:ind w:left="540" w:hanging="360"/></w:pPr></w:lvl>')
    out = [XML, '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">',
           '<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>%s</w:abstractNum>' % lvl_b,
           '<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="hybridMultilevel"/>%s</w:abstractNum>' % lvl_n,
           '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>']
    for k in range(n_ordered):                # one numbering instance per ordered list, so each restarts at 1
        out.append('<w:num w:numId="%d"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>' % (k + 2))
    out.append("</w:numbering>")
    return "".join(out)


def main():
    blocks = parse(SRC.read_text(encoding="utf-8"))
    browser = next((b for b in BROWSERS if os.path.isfile(b)), None)
    if not browser:
        sys.exit("no Chrome or Edge found to render the figures")
    PNG_DIR.mkdir(parents=True, exist_ok=True)

    body, media, rels, n_ol, pic = [], [], [], 0, 0
    for b in blocks:
        kind = b[0]
        if kind == "h":
            body.append(p_xml(b[2], {1: "Title", 2: "Heading1", 3: "Heading2"}[b[1]]))
        elif kind == "p":
            text = b[1]
            if text.startswith("**Table "):
                body.append(p_xml(text, "TableCaption"))
            elif text.startswith("**Draft technical report"):
                body.append(p_xml(text, "Subtitle"))
            else:
                body.append(p_xml(text))
        elif kind == "quote":
            body.append(p_xml(b[1], "Note"))
        elif kind == "code":
            for line in b[1]:
                body.append('<w:p><w:pPr><w:pStyle w:val="Code"/></w:pPr>%s</w:p>' % r_xml(line))
        elif kind == "list":
            if b[1] == "ol":
                n_ol += 1
                num = n_ol + 1
            else:
                num = 1
            for item in b[2]:
                body.append(p_xml(item, "ListParagraph", '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="%d"/></w:numPr>' % num))
        elif kind == "table":
            body.append(table_xml(b[1], b[2]))
            body.append('<w:p><w:pPr><w:spacing w:after="60"/></w:pPr></w:p>')
        elif kind == "fig":
            pic += 1
            svg = (HERE / b[1]).resolve()
            png = PNG_DIR / (svg.stem + ".png")
            render_png(browser, svg, png)
            pw, ph = png_size(png)
            inches = 3.5 if any(k in svg.name for k in SINGLE_COLUMN_FIGURES) else 6.5
            cx, cy = int(inches * EMU_PER_INCH), int(inches * EMU_PER_INCH * ph / pw)
            rid = "rIdImg%d" % pic
            media.append((png, "media/%s" % png.name))
            rels.append('<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/%s"/>' % (rid, png.name))
            body.append('<w:p><w:pPr><w:keepNext/><w:spacing w:before="160" w:after="0"/><w:jc w:val="center"/></w:pPr>%s</w:p>'
                        % picture_xml(rid, pic, png.name, cx, cy))
            cap = re.sub(r"^(Figure \d+\.)", r"**\1**", b[2])
            body.append(p_xml(cap, "Caption"))

    sect = ('<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>')
    document = XML + "<w:document %s><w:body>%s%s</w:body></w:document>" % (NS, "".join(body), sect)
    doc_rels = XML + ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                      '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
                      '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>'
                      '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
                      '%s</Relationships>' % "".join(rels))
    content_types = XML + ('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                           '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                           '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
                           '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                           '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                           '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
                           '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
                           '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
                           '</Types>')
    root_rels = XML + ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                       '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                       '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
                       '</Relationships>')
    title = next(b[2] for b in blocks if b[0] == "h" and b[1] == 1)
    core = XML + ('<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                  'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>%s</dc:title></cp:coreProperties>' % escape(title))

    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("docProps/core.xml", core)
        z.writestr("word/document.xml", document)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/numbering.xml", numbering_xml(n_ol))
        z.writestr("word/footer1.xml", FOOTER)
        for src, name in media:
            z.write(src, "word/" + name)
    counts = {k: sum(1 for b in blocks if b[0] == k) for k in ("h", "p", "table", "fig", "list", "code", "quote")}
    print("wrote %s (%d bytes): %s" % (OUT, OUT.stat().st_size, counts))


if __name__ == "__main__":
    main()
