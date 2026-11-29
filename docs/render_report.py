"""Render the constrained root REPORT.md to a four-page PDF using ReportLab."""
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                               Spacer, Table, TableStyle)

ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "REPORT.md"
TARGET = ROOT / "REPORT.pdf"


def inline(text):
    value = html.escape(text)
    value = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", value)
    return value


def rows(lines):
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]


def render():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"], fontSize=17,
                              leading=20, alignment=TA_CENTER, spaceAfter=5 * mm))
    styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontSize=12,
                              leading=14, spaceBefore=1.5 * mm, spaceAfter=1.5 * mm))
    styles.add(ParagraphStyle(name="H3x", parent=styles["Heading3"], fontSize=9.5,
                              leading=11, spaceBefore=1.2 * mm, spaceAfter=0.8 * mm))
    styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontSize=7.8,
                              leading=9.5, spaceAfter=1.5 * mm))
    styles.add(ParagraphStyle(name="Bulletx", parent=styles["Bodyx"], leftIndent=4 * mm,
                              firstLineIndent=-2.5 * mm, bulletIndent=1.5 * mm))
    styles.add(ParagraphStyle(name="Codex", fontName="Courier", fontSize=6.5,
                              leading=8, leftIndent=3 * mm, spaceAfter=1.5 * mm))
    page_width = A4[0] - 24 * mm
    story = []
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == "<!-- PAGE BREAK -->":
            story.append(PageBreak())
            i += 1
            continue
        if line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            story.append(Preformatted("\n".join(code), styles["Codex"])); i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-+", lines[i + 1]):
            table_lines = [lines[i]]
            i += 2  # skip Markdown separator
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i]); i += 1
            data = [[Paragraph(inline(cell), styles["Bodyx"]) for cell in row] for row in rows(table_lines)]
            table = Table(data, colWidths=[page_width / len(data[0])] * len(data[0]), repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce7ef")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#667788")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
            ]))
            story.extend([table, Spacer(1, 1.5 * mm)])
            continue
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), styles["ReportTitle"])); i += 1; continue
        if line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), styles["H2x"])); i += 1; continue
        if line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["H3x"])); i += 1; continue
        if line.startswith("- "):
            story.append(Paragraph(inline(line[2:]), styles["Bulletx"], bulletText="-")); i += 1; continue
        paragraph = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().startswith(
                ("#", "|", "- ", "```", "<!-- PAGE BREAK")):
            paragraph.append(lines[i].strip()); i += 1
        story.append(Paragraph(inline(" ".join(paragraph)), styles["Bodyx"]))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(12 * mm, 8 * mm, "Trustworthy Python Documentation Assistant")
        canvas.drawRightString(A4[0] - 12 * mm, 8 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(TARGET), pagesize=A4, leftMargin=12 * mm, rightMargin=12 * mm,
                            topMargin=10 * mm, bottomMargin=12 * mm,
                            title="Trustworthy Python Documentation Assistant")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


if __name__ == "__main__":
    render()
