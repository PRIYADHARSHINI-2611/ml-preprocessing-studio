"""PDF preprocessing report generator using ReportLab.

Produces a clean, structured, downloadable PDF report summarizing dataset
diagnostics, identified issues, approved/rejected techniques with reasons,
before-and-after statistics, and data leakage safeguards.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


# Escapes special XML characters in user-provided strings so ReportLab Paragraph
# tags never raise markup parsing errors on column names or dataset filenames.
def safe_text(value: Any) -> str:
    """Escape text safely for ReportLab Paragraph XML rendering."""
    return escape(str(value if value is not None else ""))


# Generates a complete ReportLab PDF preprocessing report and returns the output
# file path so Flask routes can serve it directly as a downloadable attachment.
def generate_pdf_report(
    output_path: str,
    profile: dict[str, Any],
    recommendations: list[dict[str, Any]],
    preprocessing_result: dict[str, Any] | None,
    ai_summary: str | None,
) -> str:
    """Build a multi-section PDF report documenting dataset profiling and preprocessing."""
    target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(target_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=f"ML Preprocessing Report - {profile.get('filename', 'Dataset')}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "StudioTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "StudioSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    h2_style = ParagraphStyle(
        "StudioH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "StudioBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    table_cell_style = ParagraphStyle(
        "StudioCell",
        parent=styles["Normal"],
        fontSize=8.2,
        leading=11,
        textColor=colors.HexColor("#1E293B"),
    )

    story: list[Any] = []
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Header
    story.append(Paragraph("ML Preprocessing Studio — Dataset Report", title_style))
    story.append(
        Paragraph(
            f"Dataset: <b>{safe_text(profile.get('filename'))}</b> | "
            f"Target: <b>{safe_text(profile.get('target_column') or 'None')}</b> "
            f"({safe_text(profile.get('task_type', 'none'))}) | Generated: {timestamp}",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1")))
    story.append(Spacer(1, 10))

    # Executive Summary
    story.append(Paragraph("1. Executive Summary", h2_style))
    summary_text = ai_summary or (
        f"Profiled {profile.get('row_count', 0)} rows and {profile.get('column_count', 0)} columns "
        f"({profile.get('overall_missing_pct', 0)}% missing cells, "
        f"{profile.get('duplicate_count', 0)} duplicate rows, and "
        f"{profile.get('problem_column_count', 0)} columns with quality warnings)."
    )
    for line in summary_text.splitlines():
        if line.strip():
            story.append(Paragraph(safe_text(line.strip()), body_style))

    # Before vs. After Table
    story.append(Paragraph("2. Before vs. After Comparison", h2_style))
    if preprocessing_result:
        before = preprocessing_result.get("before", {})
        after = preprocessing_result.get("after", {})
        comp_rows = [
            ["Metric", "Before Preprocessing", "After Preprocessing"],
            ["Row Count", str(before.get("row_count", "-")), str(after.get("row_count", "-"))],
            ["Column Count", str(before.get("column_count", "-")), str(after.get("column_count", "-"))],
            ["Missing Cells", str(before.get("missing_cells", "-")), str(after.get("missing_cells", "-"))],
            ["Duplicate Rows", str(before.get("duplicate_count", "-")), str(after.get("duplicate_count", "-"))],
        ]
    else:
        comp_rows = [
            ["Metric", "Profiled Dataset", "Status"],
            ["Row Count", str(profile.get("row_count", "-")), "Not executed yet"],
            ["Column Count", str(profile.get("column_count", "-")), "Not executed yet"],
            ["Missing Cells", str(profile.get("total_missing_cells", "-")), "Not executed yet"],
            ["Duplicate Rows", str(profile.get("duplicate_count", "-")), "Not executed yet"],
        ]

    comp_table = Table(comp_rows, colWidths=[2.1 * inch, 2.3 * inch, 2.3 * inch])
    comp_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(comp_table)
    story.append(Spacer(1, 8))

    # Leakage & Warnings
    story.append(Paragraph("3. Data Quality Warnings & Leakage Safeguards", h2_style))
    if preprocessing_result:
        leakage_msg = preprocessing_result.get("leakage_prevention", {}).get("explanation", "")
        if leakage_msg:
            story.append(Paragraph(safe_text(leakage_msg), body_style))

    flagged_cols = [c for c in profile.get("columns", []) if c.get("has_warning")]
    if flagged_cols:
        for col in flagged_cols:
            warn_labels = ", ".join(w["label"] for w in col.get("warnings", []))
            story.append(
                Paragraph(
                    f"• <b>{safe_text(col['name'])}</b> ({safe_text(col['dtype'])}): {safe_text(warn_labels)}",
                    body_style,
                )
            )
    else:
        story.append(Paragraph("No severe column quality warnings were detected.", body_style))

    if profile.get("high_correlation_pairs"):
        for pair in profile["high_correlation_pairs"]:
            story.append(
                Paragraph(
                    f"• High correlation (|r| = {pair['correlation']:.2f}): "
                    f"<b>{safe_text(pair['column_a'])}</b> &amp; <b>{safe_text(pair['column_b'])}</b>",
                    body_style,
                )
            )

    if profile.get("target_imbalance") and profile["target_imbalance"].get("is_imbalanced"):
        story.append(
            Paragraph(
                f"• Target Imbalance: {safe_text(profile['target_imbalance']['message'])}",
                body_style,
            )
        )

    # Applied & Reviewed Recommendations Table
    story.append(Paragraph("4. Preprocessing Decisions & Justifications", h2_style))
    rec_rows: list[list[Any]] = [
        [
            Paragraph("<b>Column / Scope</b>", table_cell_style),
            Paragraph("<b>Issue</b>", table_cell_style),
            Paragraph("<b>Selected Technique</b>", table_cell_style),
            Paragraph("<b>Status</b>", table_cell_style),
            Paragraph("<b>Reason</b>", table_cell_style),
        ]
    ]
    for rec in recommendations:
        rec_rows.append(
            [
                Paragraph(safe_text(rec.get("column") or "Dataset"), table_cell_style),
                Paragraph(safe_text(rec.get("issue")), table_cell_style),
                Paragraph(safe_text(rec.get("selected_technique")), table_cell_style),
                Paragraph(safe_text(rec.get("status", "accepted").title()), table_cell_style),
                Paragraph(safe_text(rec.get("reason")), table_cell_style),
            ]
        )

    rec_table = Table(
        rec_rows,
        colWidths=[1.1 * inch, 1.3 * inch, 1.2 * inch, 0.7 * inch, 2.7 * inch],
        repeatRows=1,
    )
    rec_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(rec_table)

    doc.build(story)
    return str(target_path)
