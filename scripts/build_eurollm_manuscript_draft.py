"""Build a methods-only EuroLLM-9B manuscript draft from the audited protocol."""

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path.home() / "Desktop" / "Manuscript.docx"
OUTPUT = Path.home() / "Desktop" / "Manuscript_EuroLLM-9B_Working_Draft.docx"
MARKDOWN = ROOT / "docs" / "manuscript_eurollm_9b_working_draft.md"


def main() -> None:
    doc = Document(SOURCE)
    body = doc._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)

    lines = MARKDOWN.read_text(encoding="utf-8").splitlines()
    title = next(
        value.strip()
        for i, line in enumerate(lines)
        if line == "## Proposed title"
        for value in lines[i + 1 :]
        if value.strip()
    )
    doc.add_paragraph(title, style="Title")
    note = doc.add_paragraph(style="normal")
    note.add_run("Working draft. ").bold = True
    note.add_run(
        "Data and methods for the new EuroLLM-9B study. Results, discussion, abstract, "
        "and conclusions will be written from audited Colab outputs."
    )

    in_sections = False
    in_table = False
    table_rows = []
    paragraph_lines = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            doc.add_paragraph(" ".join(paragraph_lines), style="normal")
            paragraph_lines = []

    def flush_table() -> None:
        nonlocal table_rows, in_table
        if not table_rows:
            return
        table = doc.add_table(rows=0, cols=len(table_rows[0]))
        table.style = "TableNormal"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        tblpr = table._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{side}")
            border.set(qn("w:val"), "single")
            border.set(qn("w:sz"), "4")
            border.set(qn("w:color"), "D9D9D9")
            borders.append(border)
        tblpr.append(borders)
        for row_idx, cells in enumerate(table_rows):
            row = table.add_row()
            trpr = row._tr.get_or_add_trPr()
            cant_split = OxmlElement("w:cantSplit")
            trpr.append(cant_split)
            for col_idx, value in enumerate(cells):
                cell = row.cells[col_idx]
                cell.width = Inches((2.0, 1.0, 0.75, 1.45, 1.0)[col_idx])
                cell.text = re.sub(r"\*\*", "", value)
                cell.paragraphs[0].alignment = (
                    WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                )
                if row_idx == 0 or value.startswith("**"):
                    for run in cell.paragraphs[0].runs:
                        run.bold = True
            if row_idx == 0:
                header = OxmlElement("w:tblHeader")
                header.set(qn("w:val"), "true")
                trpr.append(header)
        table_rows = []
        in_table = False

    for line in lines:
        if line == "## 3. Data and Task":
            in_sections = True
        if line == "## Result and discussion gate":
            break
        if not in_sections:
            continue
        if line.startswith("| "):
            flush_paragraph()
            if line.startswith("| ---"):
                continue
            table_rows.append([cell.strip() for cell in line.strip("|").split("|")])
            in_table = True
            continue
        if in_table:
            flush_table()
        if not line.strip():
            flush_paragraph()
        elif line.startswith("## "):
            flush_paragraph()
            doc.add_paragraph(line[3:], style="Heading 1")
        elif line.startswith("### "):
            flush_paragraph()
            doc.add_paragraph(line[4:], style="Heading 2")
        elif line.startswith("**Table "):
            flush_paragraph()
            caption = doc.add_paragraph(line.strip("*"), style="normal")
            caption.paragraph_format.keep_with_next = True
        else:
            paragraph_lines.append(line.strip().replace("`", ""))
    flush_paragraph()
    flush_table()

    doc.add_paragraph("References", style="Heading 1")
    original = Document(SOURCE)
    for paragraph in original.paragraphs:
        if paragraph.text.startswith(("Başar,", "Gordon,", "Lakens,", "Martins,", "McNemar,", "Pustejovsky,")):
            doc.add_paragraph(paragraph.text, style="normal")

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
