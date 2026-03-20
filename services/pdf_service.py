"""
pdf_service.py – Professional PDF report for DataLens portfolio analysis.

Layout:
  Page 1: Cover (title + KPIs + data quality summary + per-column table)
  Page 2+: AI Summary → Charts → Chat History → Footer
"""
import io
import re
import matplotlib
matplotlib.use("Agg")
import pandas as pd
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable, KeepTogether,
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from models.schemas import AnalysisResult


# ── Brand Colour Palette ─────────────────────────────────────────────────────
# Purple100:      #2D0C6D  primary dark — titles, table headers
# LightPurple100: #625AAB  secondary — subheadings, borders
# Navy100:        #04315B  body text, dark accents
# Green100:       #427D26  success, complete, positive values
# LightGreen100:  #74A433  mild positive, hover states
# Berry100:       #9F237A  CTA accent, section labels, highlights
DARK_BLUE  = colors.HexColor("#2D0C6D")   # Purple100
MID_BLUE   = colors.HexColor("#625AAB")   # LightPurple100
NAVY       = colors.HexColor("#04315B")   # Navy100
LIGHT_BLUE = colors.HexColor("#ece8f8")   # Purple100 tint (backgrounds)
ACCENT     = colors.HexColor("#9F237A")   # Berry100
GREEN      = colors.HexColor("#427D26")   # Green100
LIGHT_GREEN= colors.HexColor("#74A433")   # LightGreen100
GREY_BG    = colors.HexColor("#f5f3fb")   # Purple tint
GREY_TEXT  = colors.HexColor("#625AAB")   # LightPurple100
GREEN_BG   = colors.HexColor("#edf7e6")   # Green100 tint
GREEN_TEXT = colors.HexColor("#427D26")   # Green100
WARN_BG    = colors.HexColor("#fdf3fa")   # Berry100 tint
WARN_TEXT  = colors.HexColor("#9F237A")   # Berry100
RED_BG     = colors.HexColor("#fff0f6")   # Berry100 light tint
RED_TEXT   = colors.HexColor("#7a1058")   # Berry100 dark


# ── Styles ────────────────────────────────────────────────────────────────────
def _make_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title":    ParagraphStyle("PTitle", parent=base["Title"],
                                    fontSize=20, textColor=DARK_BLUE,  # Purple100
                                    spaceAfter=3, alignment=TA_LEFT),
        "subtitle": ParagraphStyle("PSub", parent=base["Normal"],
                                    fontSize=8.5, textColor=MID_BLUE,  # LightPurple100
                                    spaceAfter=10),
        "h1":       ParagraphStyle("PH1", parent=base["Heading1"],
                                    fontSize=11, textColor=DARK_BLUE,  # Purple100
                                    spaceBefore=8, spaceAfter=3),
        "h2":       ParagraphStyle("PH2", parent=base["Heading2"],
                                    fontSize=9.5, textColor=ACCENT,  # Berry100
                                    spaceBefore=5, spaceAfter=2),
        "body":     ParagraphStyle("PBody", parent=base["Normal"],
                                    fontSize=8, leading=12, spaceAfter=3),
        "small":    ParagraphStyle("PSmall", parent=base["Normal"],
                                    fontSize=6.5, textColor=MID_BLUE),  # LightPurple100
        "caption":  ParagraphStyle("PCaption", parent=base["Normal"],
                                    fontSize=7, textColor=MID_BLUE,  # LightPurple100
                                    spaceAfter=3, leading=10),
        "warn":     ParagraphStyle("PWarn", parent=base["Normal"],
                                    fontSize=7.5, textColor=WARN_TEXT,
                                    backColor=WARN_BG, leading=12,
                                    leftIndent=6, rightIndent=6,
                                    spaceAfter=3),
        "ok":       ParagraphStyle("POk", parent=base["Normal"],
                                    fontSize=7.5, textColor=GREEN_TEXT,
                                    backColor=GREEN_BG, leading=12,
                                    leftIndent=6, rightIndent=6),
        "chat_q":   ParagraphStyle("PChatQ", parent=base["Normal"],
                                    fontSize=8, fontName="Helvetica-Bold",
                                    textColor=DARK_BLUE, spaceAfter=2),  # Purple100
        "chat_a":   ParagraphStyle("PChatA", parent=base["Normal"],
                                    fontSize=8, textColor=colors.HexColor("#333333"),
                                    leftIndent=10, spaceAfter=8, leading=12),
    }


# ── Table builders ────────────────────────────────────────────────────────────
def _kpi_table(rows: list, col_widths: list) -> Table:
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), DARK_BLUE),     # Purple100 header
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 7),
        ("BACKGROUND",    (0, 1), (-1, 1), LIGHT_BLUE),    # Purple tint values
        ("FONTSIZE",      (0, 1), (-1, 1), 11),
        ("FONTNAME",      (0, 1), (-1, 1), "Helvetica-Bold"),
        ("TEXTCOLOR",     (0, 1), (-1, 1), NAVY),          # Navy body text
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("GRID",          (0, 0), (-1, -1), 0.3, MID_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _data_table(rows: list, col_widths: list,
                extra_styles: list | None = None) -> Table:
    """Standard data table with brand colour header and alternating rows."""
    t = Table(rows, colWidths=col_widths)
    style = [
        ("BACKGROUND",     (0, 0), (-1, 0), MID_BLUE),    # LightPurple100
        ("TEXTCOLOR",      (0, 0), (-1, 0), colors.white),
        ("FONTNAME",       (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",       (0, 0), (-1, 0), 7),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREY_BG]),
        ("FONTSIZE",       (0, 1), (-1, -1), 7),
        ("TEXTCOLOR",      (0, 1), (-1, -1), NAVY),       # Navy body text
        ("ALIGN",          (0, 0), (-1, -1), "CENTER"),
        ("ALIGN",          (0, 0), (0, -1), "LEFT"),
        ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
        ("GRID",           (0, 0), (-1, -1), 0.25, MID_BLUE),
        ("TOPPADDING",     (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",  (0, 0), (-1, -1), 3),
        ("LEFTPADDING",    (0, 0), (0, -1), 5),
    ]
    if extra_styles:
        style.extend(extra_styles)
    t.setStyle(TableStyle(style))
    return t


# ── Other helpers ─────────────────────────────────────────────────────────────
def _section(story: list, title: str, styles: dict, W: float) -> None:
    story.append(Paragraph(title, styles["h1"]))
    story.append(HRFlowable(width=W, thickness=0.5,
                            color=MID_BLUE, spaceAfter=4))


def _md_to_rl(text: str) -> str:
    text = text.replace("∗∗", "**").replace("∗", "*")
    text = re.sub(r'\*\*([^*]+)\*\*\s*\*\*([^*]+)\*\*',
                  lambda m: f"**{m.group(1)} {m.group(2)}**", text)
    text = text.replace('$', '&#36;')
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    return text


def _add_chart(story, img_bytes, title, caption, styles, W,
               width_in=6.8, height_in=4.0):
    buf = io.BytesIO(img_bytes)
    story.append(KeepTogether([
        Paragraph(title, styles["h2"]),
        Paragraph(caption, styles["caption"]) if caption else Spacer(1, 1),
        Spacer(1, 0.05 * inch),
        Image(buf, width=width_in * inch, height=height_in * inch),
        Spacer(1, 0.12 * inch),
    ]))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
def generate_pdf(
    result: AnalysisResult,
    df: pd.DataFrame,
    charts: list | dict | None = None,
    chat_history: list | None = None,
    key_findings: str = "",
    col_suggestions: str = "",
    viz_charts: dict | None = None,
    advanced_charts: dict | None = None,
) -> bytes:
    # Normalise charts to flat list
    charts_list: list = []
    if isinstance(charts, list):
        charts_list = [c for c in charts if c and c.get("bytes")]
    elif isinstance(charts, dict):
        for key in ["line", "scatter", "box", "bar"]:
            entry = charts.get(key)
            if entry and entry.get("bytes"):
                charts_list.append({
                    "bytes":   entry["bytes"],
                    "title":   entry.get("title", key.capitalize() + " Chart"),
                    "caption": entry.get("caption", ""),
                })

    out_buf = io.BytesIO()
    doc = SimpleDocTemplate(
        out_buf, pagesize=letter,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
    )
    S  = _make_styles()
    ov = result.overview
    W  = 7.1 * inch
    story: list = []

    # ── Pre-compute quality metrics ───────────────────────────────────────────
    total_cells  = ov.rows * ov.columns or 1
    dup_pct      = round(ov.duplicate_rows / ov.rows * 100, 1) if ov.rows else 0
    miss_pct_all = round(ov.missing_cells / total_cells * 100, 2)
    complete     = ov.rows - ov.duplicate_rows
    complete_pct = round(complete / ov.rows * 100, 1) if ov.rows else 0
    high_missing = [c for c in result.column_stats if (c.missing_pct or 0) >= 20]
    some_missing = [c for c in result.column_stats if 5 <= (c.missing_pct or 0) < 20]

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 1 — Cover + Data Quality
    # ══════════════════════════════════════════════════════════════════════════

    # ── Report header ─────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Portfolio Data Analysis Report", S["title"]))
    story.append(HRFlowable(width=W, thickness=3.0, color=ACCENT, spaceAfter=4))
    story.append(Paragraph(
        f"Dataset: <b>{ov.filename}</b>  ·  "
        f"Generated: {datetime.now().strftime('%d %b %Y  %H:%M')}",
        S["subtitle"],
    ))

    # ── Portfolio overview KPIs ───────────────────────────────────────────────
    story.append(KeepTogether([
        Paragraph("Portfolio Overview", S["h1"]),
        HRFlowable(width=W, thickness=0.5, color=LIGHT_BLUE, spaceAfter=4),
        _kpi_table(
            [["Total Rows", "Columns", "Numeric Cols", "Categorical Cols",
              "Datetime Cols"],
             [f"{ov.rows:,}", str(ov.columns),
              str(len(ov.numeric_cols)), str(len(ov.categorical_cols)),
              str(len(ov.datetime_cols))]],
            [W / 5] * 5,
        ),
        Spacer(1, 0.12 * inch),
    ]))

    # ── Data Quality KPIs ─────────────────────────────────────────────────────
    story.append(KeepTogether([
        Paragraph("Data Quality Summary", S["h1"]),
        HRFlowable(width=W, thickness=0.5, color=LIGHT_BLUE, spaceAfter=4),
        _kpi_table(
            [["Duplicate Rows", "Missing Cells", "Missing Cell %",
              "Complete Rows", "Completeness"],
             [f"{ov.duplicate_rows:,}  ({dup_pct}%)",
              f"{ov.missing_cells:,}",
              f"{miss_pct_all}%",
              f"{complete:,}",
              f"{complete_pct}%"]],
            [W / 5] * 5,
        ),
        Spacer(1, 0.1 * inch),
    ]))

    # ── Per-column quality table ───────────────────────────────────────────────
    col_rows: list = [["Column", "Type", "Non-null",
                        "Missing", "Missing %", "Status", "Range / Unique"]]
    cw = [1.55*inch, 0.75*inch, 0.72*inch,
          0.62*inch, 0.68*inch, 0.88*inch, 1.6*inch]
    row_bg_styles = []

    for i, c in enumerate(result.column_stats, start=1):
        mp = c.missing_pct or 0.0
        if mp >= 20:
            status = "High missing"
            row_bg_styles.append(("BACKGROUND", (0, i), (-1, i), RED_BG))
            row_bg_styles.append(("TEXTCOLOR",  (5, i), (5, i),  RED_TEXT))
        elif mp >= 5:
            status = "Some missing"
            row_bg_styles.append(("BACKGROUND", (0, i), (-1, i), WARN_BG))
            row_bg_styles.append(("TEXTCOLOR",  (5, i), (5, i),  WARN_TEXT))
        elif mp > 0:
            status = "Low missing"
        else:
            status = "Complete"
            row_bg_styles.append(("TEXTCOLOR", (5, i), (5, i), GREEN_TEXT))

        if c.dtype == "numeric":
            rng = (f"{c.min:,.1f} – {c.max:,.1f}"
                   if c.min is not None else "—")
        elif c.dtype == "categorical":
            rng = f"{c.unique_count:,} unique" if c.unique_count else "—"
        else:
            rng = "—"

        col_rows.append([
            c.name, c.dtype.capitalize(),
            f"{c.count:,}", f"{int(c.missing):,}", f"{mp:.1f}%",
            status, rng,
        ])

    story.append(KeepTogether([
        _data_table(col_rows, cw, extra_styles=row_bg_styles),
        Spacer(1, 0.1 * inch),
    ]))

    # ── Quality warnings / clean notice ───────────────────────────────────────
    warnings_list = []
    if ov.duplicate_rows > 0:
        warnings_list.append(
            f"<b>Duplicate rows:</b> {ov.duplicate_rows:,} ({dup_pct}%) — "
            "consider deduplication before analysis."
        )
    if high_missing:
        names = ", ".join(c.name for c in high_missing[:6])
        extra = f" + {len(high_missing)-6} more" if len(high_missing) > 6 else ""
        warnings_list.append(
            f"<b>High missing (&ge;20%):</b> {names}{extra}"
        )
    if some_missing:
        names = ", ".join(c.name for c in some_missing[:6])
        extra = f" + {len(some_missing)-6} more" if len(some_missing) > 6 else ""
        warnings_list.append(
            f"<b>Some missing (5–20%):</b> {names}{extra}"
        )

    if warnings_list:
        for w in warnings_list:
            story.append(Paragraph(w, S["warn"]))
            story.append(Spacer(1, 0.03 * inch))
    else:
        story.append(Paragraph(
            "✓  No data quality issues — dataset is complete with no duplicates "
            "or significant missing values.",
            S["ok"],
        ))

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 2+ — AI Summary → Charts → Chat
    # ══════════════════════════════════════════════════════════════════════════
    story.append(PageBreak())

    # ── AI Summary ────────────────────────────────────────────────────────────
    _section(story, "AI-Generated Summary", S, W)
    for para in result.ai_summary.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        for line in para.split("\n"):
            line = line.strip()
            if line:
                story.append(Paragraph(_md_to_rl(line), S["body"]))
    story.append(Spacer(1, 0.15 * inch))

    # ── Charts ────────────────────────────────────────────────────────────────
    if charts_list:
        story.append(PageBreak())
        _section(story, "Charts", S, W)
        story.append(Spacer(1, 0.08 * inch))
        chart_h = 3.5 if len(charts_list) > 2 else 4.1
        for entry in charts_list:
            _add_chart(
                story,
                img_bytes=entry["bytes"],
                title=entry.get("title", "Chart"),
                caption=entry.get("caption", ""),
                styles=S, W=W,
                width_in=6.8, height_in=chart_h,
            )

    # ── Chat History ──────────────────────────────────────────────────────────
    if chat_history:
        exchanges = [m for m in chat_history
                     if m.get("role") in ("user", "assistant")]
        if exchanges:
            story.append(PageBreak())
            _section(story, "AI Chat History", S, W)
            story.append(Paragraph(
                "Selected questions and answers from the analysis session.",
                S["caption"],
            ))
            story.append(Spacer(1, 0.08 * inch))

            for msg in exchanges:
                role    = msg.get("role", "")
                raw_txt = msg.get("content", "").strip()
                if not raw_txt:
                    continue
                if "=== PORTFOLIO DATA CONTEXT" in raw_txt:
                    raw_txt = raw_txt.split("=== END CONTEXT ===")[-1].strip()
                    if raw_txt.startswith("Question:"):
                        raw_txt = raw_txt[len("Question:"):].strip()

                if role == "user":
                    story.append(Paragraph(f"Q: {_md_to_rl(raw_txt)}", S["chat_q"]))
                else:
                    for para in raw_txt.split("\n\n"):
                        para = para.strip()
                        if para:
                            for line in para.split("\n"):
                                line = line.strip()
                                if line:
                                    story.append(Paragraph(
                                        _md_to_rl(line), S["chat_a"]
                                    ))

            story.append(Spacer(1, 0.15 * inch))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.3 * inch))
    story.append(HRFlowable(width=W, thickness=0.4, color=MID_BLUE))
    story.append(Paragraph(
        f"DataLens  ·  AI analysis powered by Munich Re internal LLM  ·  "
        f"{datetime.now().strftime('%d %b %Y')}",
        S["small"],
    ))

    doc.build(story)
    return out_buf.getvalue()