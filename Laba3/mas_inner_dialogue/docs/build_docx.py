"""Сборка DOCX из markdown-разделов (docs/parts). Запуск: python docs/build_docx.py"""
import os
import re
import sys
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.section import WD_SECTION, WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Inches, RGBColor
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT = "Times New Roman"


def set_font(run, size=12, bold=None, mono=False, italic=None):
    run.font.name = "Courier New" if mono else FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), run.font.name)
    run._element.rPr.rFonts.set(qn("w:cs"), run.font.name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_runs(p, text, size=12, bold=False):
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            set_font(p.add_run(part[2:-2]), size, True)
        else:
            set_font(p.add_run(part), size, bold)


def shade(cell, color="E7E6E6"):
    tcPr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def add_page_number(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = txt
        run._r.append(el)
    set_font(run, 10)


def new_doc():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7)
    s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(2.5), Cm(1.5), Cm(2), Cm(2)
    st = d.styles["Normal"]
    st.font.name = FONT
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.font.size = Pt(12)
    for name, size in (("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 12)):
        h = d.styles[name]
        h.font.name = FONT
        h.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        h.element.rPr.rFonts.set(qn("w:ascii"), FONT)
        h.element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.color.rgb = RGBColor(0, 0, 0)
        h.paragraph_format.space_before = Pt(14)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
    add_page_number(s)
    return d


def col_widths(rows, total_cm=17.0):
    n = len(rows[0])
    w = [1.0] * n
    for r in rows:
        for i, c in enumerate(r[:n]):
            w[i] = max(w[i], min(len(c), 70))
    w = [max(x, 26) ** 0.85 for x in w]
    s = sum(w)
    return [total_cm * x / s for x in w]


def add_table(d, rows):
    t = d.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    widths = col_widths(rows)
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    for el in tblPr.findall(qn("w:tblW")):
        tblPr.remove(el)
    tw = OxmlElement("w:tblW")
    tw.set(qn("w:w"), str(int(sum(widths) / 2.54 * 1440)))
    tw.set(qn("w:type"), "dxa")
    tblPr.append(tw)
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
    for i, r in enumerate(rows):
        for j, text in enumerate(r):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            add_runs(p, text, 10, bold=(i == 0))
            if i == 0:
                shade(cell)
    if rows:
        trPr = t.rows[0]._tr.get_or_add_trPr()
        el = OxmlElement("w:tblHeader")
        el.set(qn("w:val"), "true")
        trPr.append(el)
    d.add_paragraph().paragraph_format.space_after = Pt(2)


STATE = {"back_to_portrait": False}


def switch(d, landscape):
    s = d.add_section(WD_SECTION.NEW_PAGE)
    s.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    s.page_width, s.page_height = (Cm(29.7), Cm(21)) if landscape else (Cm(21), Cm(29.7))
    s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = (
        (Cm(2), Cm(2), Cm(1.5), Cm(1.5)) if landscape else (Cm(2.5), Cm(1.5), Cm(2), Cm(2)))


def add_image(d, path, landscape=False):
    full = os.path.join(ROOT, path)
    with Image.open(full) as im:
        w, h = im.size
    max_w, max_h = (25.0, 14.0) if landscape else (16.0, 17.0)
    width = max_w
    height = width * h / w
    if height > max_h:
        height = max_h
        width = height * w / h
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(full, width=Cm(width))


def render(d, text):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            for b in block:
                p = d.add_paragraph()
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.left_indent = Cm(0.3)
                set_font(p.add_run(b if b else " "), 7.5, mono=True)
            d.add_paragraph().paragraph_format.space_after = Pt(2)
        elif ln.startswith("# "):
            d.add_heading(ln[2:], level=1)
        elif ln.startswith("## "):
            d.add_heading(ln[3:], level=2)
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"-+", c) for c in cells):
                    rows.append(cells)
                i += 1
            add_table(d, rows)
            continue
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)(\{landscape\})?", ln)
            land = bool(m.group(3))
            if land:
                switch(d, True)
                STATE["back_to_portrait"] = True
            add_image(d, m.group(2), land)
        elif re.match(r"^- ", ln):
            p = d.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(2)
            add_runs(p, ln[2:])
        elif re.match(r"^\d+\. ", ln):
            num, rest = ln.split(". ", 1)
            p = d.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            p.paragraph_format.space_after = Pt(2)
            add_runs(p, f"{num}. {rest}")
        elif ln.strip():
            p = d.add_paragraph()
            p.paragraph_format.space_after = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, ln)
            if STATE["back_to_portrait"]:
                STATE["back_to_portrait"] = False
                switch(d, False)
        i += 1


def title_page(d, lines):
    for _ in range(5):
        d.add_paragraph()
    for text, size, bold in lines:
        p = d.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        set_font(p.add_run(text), size, bold)
    d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
