"""Render the complete EuroLLM-9B manuscript source using the original DOCX styles."""

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "Desktop" / "Manuscript.docx"
MARKDOWN = ROOT / "docs" / "manuscript_eurollm_9b_revision.md"
OUTPUT = Path.home() / "Desktop" / "Manuscript_EuroLLM-9B_Revised.docx"


def plain(text: str) -> str:
    return re.sub(r"\*\*|`", "", text.strip())


def add_table(doc: Document, rows: list[list[str]]) -> None:
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError("Inconsistent Markdown table columns")
    table = doc.add_table(rows=0, cols=columns)
    table.style = "TableNormal"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    width = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
    first = 2.0 if columns >= 5 else 1.5
    remaining = (width / Inches(1) - first) / (columns - 1)
    col_widths = [Inches(first)] + [Inches(remaining)] * (columns - 1)
    for idx, values in enumerate(rows):
        row = table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if idx == 0:
            header = OxmlElement("w:tblHeader")
            header.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(header)
        for j, value in enumerate(values):
            cell = row.cells[j]
            cell.width = col_widths[j]
            cell.text = plain(value)
            cell.paragraphs[0].alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            )
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(7.5 if columns >= 7 else 8.5)
                if idx == 0 or value.startswith("**"):
                    run.bold = True


def main() -> None:
    doc = Document(SOURCE)
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)

    paragraph_lines: list[str] = []
    table_rows: list[list[str]] = []
    in_references = False

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            paragraph = doc.add_paragraph(plain(" ".join(paragraph_lines)), style="normal")
            if in_references:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                paragraph.paragraph_format.line_spacing = 1.0
                paragraph.paragraph_format.space_after = Pt(3)
                paragraph.paragraph_format.left_indent = Inches(0.2)
                paragraph.paragraph_format.first_line_indent = Inches(-0.2)
                for run in paragraph.runs:
                    run.font.size = Pt(10)
            paragraph_lines = []

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            add_table(doc, table_rows)
            table_rows = []

    for line in MARKDOWN.read_text(encoding="utf-8").splitlines():
        if line.startswith("| "):
            flush_paragraph()
            if not line.startswith("| ---"):
                table_rows.append([value.strip() for value in line.strip("|").split("|")])
            continue
        flush_table()
        if not line.strip():
            flush_paragraph()
        elif line.startswith("# "):
            flush_paragraph()
            doc.add_paragraph(plain(line[2:]), style="Title")
        elif line.startswith("## "):
            flush_paragraph()
            heading = doc.add_paragraph(plain(line[3:]), style="Heading 1")
            heading.paragraph_format.keep_with_next = True
            in_references = line[3:].strip() == "References"
        elif line.startswith("### "):
            flush_paragraph()
            heading = doc.add_paragraph(plain(line[4:]), style="Heading 2")
            heading.paragraph_format.keep_with_next = True
        elif line.startswith("**Table "):
            flush_paragraph()
            caption = doc.add_paragraph(plain(line), style="normal")
            caption.paragraph_format.keep_with_next = True
            if line.startswith("**Table 2."):
                caption.paragraph_format.page_break_before = True
        else:
            paragraph_lines.append(line)
    flush_paragraph()
    flush_table()
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
