"""
Mark Wang and William Wang
CSE 163
Build the Part 3 report PDF from report.md.

Parses the markdown report into a cleanly typeset Word document: black text
in a serif body font, custom bold headings (no theme colors or rules), a
plain bordered dataset table, embedded figures with captions, and numbered
pages. A Word COM export turns the .docx into the final PDF.
"""

from __future__ import annotations

import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

MD = "report.md"
OUT = "report.docx"
BODY_FONT = "Georgia"
BLACK = RGBColor(0, 0, 0)


def add_page_number(doc: Document) -> None:
    """Put a centered page number field in the footer."""
    footer = doc.sections[0].footer
    para = footer.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run()
    run.font.color.rgb = BLACK
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.append(fld)


def add_heading(doc: Document, text: str, size: float, center: bool = False,
                before: float = 6, after: float = 4) -> None:
    """Add a bold black heading paragraph with no theme styling."""
    para = doc.add_paragraph()
    if center:
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(before)
    para.paragraph_format.space_after = Pt(after)
    para.paragraph_format.keep_with_next = True
    run = para.add_run(text)
    run.bold = True
    run.font.size = Pt(size)
    run.font.color.rgb = BLACK
    run.font.name = BODY_FONT


def add_rich_text(paragraph, text: str) -> None:
    """Add paragraph runs in black, honoring **bold** markers."""
    for part in re.split(r"(\*\*.*?\*\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            run = paragraph.add_run(part)
        run.font.color.rgb = BLACK


def add_table(doc: Document, rows: list[list[str]]) -> None:
    """Render a markdown table with a plain border and a bold header."""
    table = doc.add_table(rows=0, cols=len(rows[0]))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        cells = table.add_row().cells
        for c, val in enumerate(row):
            cells[c].text = ""
            para = cells[c].paragraphs[0]
            run = para.add_run(val)
            run.font.size = Pt(8)
            run.font.name = BODY_FONT
            run.font.color.rgb = BLACK
            if r == 0:
                run.bold = True
    doc.add_paragraph()


def build() -> None:
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.size = Pt(11)
    normal.font.name = BODY_FONT
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)
    add_page_number(doc)

    lines = open(MD, encoding="utf-8").read().split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("### "):
            add_heading(doc, line[4:].strip(), size=12, before=9, after=3)
        elif line.startswith("## "):
            add_heading(doc, line[3:].strip(), size=13.5, before=13, after=5)
        elif line.startswith("# "):
            add_heading(doc, line[2:].strip(), size=20, center=True,
                        before=0, after=12)
        elif line.startswith("[Figure:"):
            path = line[len("[Figure:"):].rstrip("]").strip()
            if os.path.exists(path):
                doc.add_picture(path, width=Inches(5.4))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r"^Figure \d+:", line):
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.space_after = Pt(8)
            run = cap.add_run(line)
            run.italic = True
            run.font.size = Pt(9)
            run.font.color.rgb = BLACK
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                raw = lines[i].strip().strip("|")
                cells = [c.strip() for c in raw.split("|")]
                if not re.match(r"^[\s:\-|]+$", raw):
                    rows.append(cells)
                i += 1
            add_table(doc, rows)
            continue
        else:
            para = doc.add_paragraph()
            add_rich_text(para, line)
        i += 1
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
