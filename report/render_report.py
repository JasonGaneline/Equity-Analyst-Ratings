"""
render_report.py -- Render CS439_Interim_Report.md to PDF via reportlab.

Minimal Markdown subset supported: # title, ## headings, **bold**, `code`,
- bullets, | tables |, and ![alt](path) figures. Run:
  pip install reportlab
  python report/render_report.py
"""

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

REPORT = Path(__file__).resolve().parent
SRC = REPORT / "CS439_Interim_Report.md"
DST = REPORT / "CS439_Interim_Report.pdf"


def clean(s: str) -> str:
    s = (s.replace("\u2212", "-").replace("\u00d7", "x").replace("\u2192", "->")
         .replace("\u00b1", "+/-").replace("\u2265", ">=").replace("\u2264", "<="))
    return s


def markup(s: str) -> str:
    s = html.escape(clean(s), quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`([^`]+)`", r'<font name="Courier" size="8">\1</font>', s)
    return s


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(LETTER[0] / 2, 0.55 * inch,
                             f"CS439 Interim Report - Jason Ganeline and Jonathan Dereka - Page {doc.page}")
    canvas.restoreState()


def parse(md_lines):
    ss = getSampleStyleSheet()
    title = ParagraphStyle("Title2", parent=ss["Title"], fontSize=17, leading=21, spaceAfter=4)
    sub = ParagraphStyle("Sub", parent=ss["Normal"], alignment=TA_CENTER, fontSize=10, spaceAfter=10)
    h1 = ParagraphStyle("H1x", parent=ss["Heading1"], fontSize=13, leading=16, spaceBefore=14, spaceAfter=6,
                        textColor=colors.HexColor("#1a3a5c"))
    body = ParagraphStyle("Body", parent=ss["Normal"], fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
    bullet = ParagraphStyle("Bullet", parent=body, leftIndent=16, bulletIndent=6, spaceAfter=3)
    cap = ParagraphStyle("Cap", parent=ss["Normal"], alignment=TA_CENTER, fontSize=8.5,
                         textColor=colors.grey, spaceBefore=2, spaceAfter=10)
    cell = ParagraphStyle("Cell", parent=ss["Normal"], fontSize=8, leading=10)
    cellh = ParagraphStyle("CellH", parent=cell, fontName="Helvetica-Bold")

    story = []
    i = 0
    text_buf = []

    def flush_text():
        if text_buf:
            story.append(Paragraph(markup(" ".join(text_buf)), body))
            text_buf.clear()

    while i < len(md_lines):
        line = md_lines[i].rstrip("\n")
        s = line.strip()
        if s.startswith("|") and i + 1 < len(md_lines) and set(md_lines[i + 1].strip()) <= set("|-: "):
            flush_text()
            rows = []
            while i < len(md_lines) and md_lines[i].strip().startswith("|"):
                cells = [c.strip() for c in md_lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            header, data = rows[0], rows[2:]
            tdata = [[Paragraph(markup(c), cellh) for c in header]]
            tdata += [[Paragraph(markup(c), cell) for c in r] for r in data]
            t = Table(tdata, repeatRows=1)
            t.setStyle(TableStyle([
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe7f3")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(t)
            story.append(Spacer(1, 8))
            continue
        if s.startswith("!["):
            flush_text()
            m = re.match(r"!\[(.*?)\]\((.*?)\)", s)
            alt, path = m.group(1), m.group(2)
            img = Image(path, width=6.3 * inch, height=2.6 * inch)
            img.hAlign = "CENTER"
            # preserve aspect ratio
            from PIL import Image as PILImage
            with PILImage.open(path) as im:
                w, h = im.size
            img_height = 6.3 * inch * h / w
            img.drawHeight = img_height
            story.append(img)
            story.append(Paragraph(f"Figure: {markup(alt)}", cap))
            i += 1
            continue
        if s.startswith("## "):
            flush_text()
            story.append(Paragraph(markup(s[3:]), h1))
        elif s.startswith("# "):
            flush_text()
            story.append(Paragraph(markup(s[2:]), title))
        elif s.startswith("**CS439"):
            flush_text()
            story.append(Paragraph(markup(s), sub))
        elif s.startswith("- "):
            flush_text()
            story.append(Paragraph(markup(s[2:]), bullet, bulletText="\u2022"))
        elif s == "":
            flush_text()
        else:
            text_buf.append(s)
        i += 1
    flush_text()
    return story


def main():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = SimpleDocTemplate(str(DST), pagesize=LETTER,
                            leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                            title="CS439 Interim Report",
                            author="Jason Ganeline and Jonathan Dereka")
    doc.build(parse(lines), onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {DST} ({DST.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
