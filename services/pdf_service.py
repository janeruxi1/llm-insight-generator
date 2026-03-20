"""
pdf_service.py – Generates a polished multi-page PDF report using ReportLab.
New sections appended at the end: distribution+KDE, box plots,
correlation heatmap, categorical bar charts, categorical pie charts.
"""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable,
)
from reportlab.lib.enums import TA_LEFT
from models.schemas import AnalysisResult


# ── Colour palette ────────────────────────────────────────────────────────────
DARK_BLUE  = colors.HexColor("#1a2744")
MID_BLUE   = colors.HexColor("#2e4a8f")
LIGHT_BLUE = colors.HexColor("#dce8f7")
ACCENT     = colors.HexColor("#e85d26")
GREY_BG    = colors.HexColor("#f4f6fa")


def _make_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title":    ParagraphStyle("ReportTitle", parent=base["Title"],
                                   fontSize=26, textColor=DARK_BLUE,
                                   spaceAfter=6, alignment=TA_LEFT),
        "subtitle": ParagraphStyle("Subtitle", parent=base["Normal"],
                                   fontSize=11, textColor=MID_BLUE, spaceAfter=20),
        "h1":       ParagraphStyle("H1", parent=base["Heading1"],
                                   fontSize=14, textColor=DARK_BLUE,
                                   spaceBefore=14, spaceAfter=6),
        "h2":       ParagraphStyle("H2", parent=base["Heading2"],
                                   fontSize=11, textColor=MID_BLUE,
                                   spaceBefore=10, spaceAfter=4),
        "body":     ParagraphStyle("Body", parent=base["Normal"],
                                   fontSize=9, leading=14, spaceAfter=6),
        "small":    ParagraphStyle("Small", parent=base["Normal"],
                                   fontSize=8, textColor=colors.grey),
    }


def _stat_table(rows: list, col_widths: list) -> Table:
    t = Table(rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), MID_BLUE),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0), 9),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.white, GREY_BG]),
        ("FONTSIZE",      (0, 1), (-1, -1), 8),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#ccd4e0")),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _two_col_grid(buffers: list[io.BytesIO], w: float, h: float,
                  page_w: float) -> list:
    """Lay out a list of image buffers in a 2-column grid. Returns story items."""
    items = []
    images = [Image(b, width=w, height=h) for b in buffers]
    for i in range(0, len(images), 2):
        row = images[i:i+2]
        while len(row) < 2:
            row.append(Spacer(w, h))
        t = Table([row], colWidths=[page_w / 2] * 2)
        t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
        items.append(t)
        items.append(Spacer(1, 0.1 * inch))
    return items


def _old_correlation_bar(pairs: list[dict]) -> io.BytesIO | None:
    """Horizontal bar chart of top correlated pairs (kept from original)."""
    if not pairs:
        return None
    labels = [f"{p['col_a']} / {p['col_b']}" for p in pairs[:8]]
    values = [p["correlation"] for p in pairs[:8]]
    bar_colors = ["#e85d26" if v > 0 else "#2e4a8f" for v in values]
    fig, ax = plt.subplots(figsize=(6.5, max(2, len(labels) * 0.45)))
    ax.barh(labels[::-1], values[::-1], color=bar_colors[::-1], height=0.6)
    ax.set_xlabel("Pearson r", fontsize=8)
    ax.set_xlim(-1, 1)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.tick_params(labelsize=7)
    ax.set_title("Top Correlations", fontsize=9, fontweight="bold", pad=6)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


# ── Main entry point ──────────────────────────────────────────────────────────

def generate_pdf(result: AnalysisResult, df: pd.DataFrame,
                 viz_charts: dict | None = None,
                 key_findings: str = "",
                 advanced_charts: dict | None = None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
    )
    styles = _make_styles()
    story  = []
    ov     = result.overview
    W      = 7.0 * inch

    # ── Cover ─────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph("Data Analysis Report", styles["title"]))
    story.append(HRFlowable(width=W, thickness=2, color=ACCENT, spaceAfter=6))
    story.append(Paragraph(f"Dataset: <b>{ov.filename}</b>", styles["subtitle"]))
    kpi_rows = [
        ["Rows", "Columns", "Numeric", "Categorical", "Missing Cells", "Duplicates"],
        [f"{ov.rows:,}", str(ov.columns), str(len(ov.numeric_cols)),
         str(len(ov.categorical_cols)), f"{ov.missing_cells:,}", str(ov.duplicate_rows)],
    ]
    story.append(_stat_table(kpi_rows, [W / 6] * 6))
    story.append(Spacer(1, 0.25 * inch))

    # ── AI Summary ────────────────────────────────────────────────────────────
    story.append(Paragraph("AI-Generated Insights", styles["h1"]))
    story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
    for para in result.ai_summary.split("\n\n"):
        para = para.strip()
        if para:
            story.append(Paragraph(para, styles["body"]))
    story.append(PageBreak())

    # ── Key Findings ─────────────────────────────────────────────────────────
    if key_findings:
        story.append(Paragraph("Top 3 Key Findings", styles["h1"]))
        story.append(HRFlowable(width=W, thickness=2, color=ACCENT, spaceAfter=6))
        # Parse findings into blocks
        blocks = key_findings.strip().split("FINDING")
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            lines = block.split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if line[0].isdigit() and ":" in line:
                    # Finding title
                    story.append(Spacer(1, 0.1 * inch))
                    story.append(Paragraph(
                        f"<b>Finding {line}</b>", styles["h2"]
                    ))
                else:
                    story.append(Paragraph(line, styles["body"]))
        story.append(PageBreak())

    # ── Numeric Statistics ────────────────────────────────────────────────────
    numeric_stats = [c for c in result.column_stats if c.dtype == "numeric"]
    if numeric_stats:
        story.append(Paragraph("Numeric Column Statistics", styles["h1"]))
        story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
        header = ["Column", "Count", "Mean", "Median", "Std Dev", "Min", "Max", "Outliers"]
        cw = [1.4*inch, 0.7*inch, 0.75*inch, 0.75*inch, 0.75*inch, 0.75*inch, 0.75*inch, 0.7*inch]
        rows = [header] + [
            [c.name, f"{c.count:,}", f"{c.mean:.3g}", f"{c.median:.3g}",
             f"{c.std:.3g}", f"{c.min:.3g}", f"{c.max:.3g}", str(c.outlier_count)]
            for c in numeric_stats
        ]
        story.append(_stat_table(rows, cw))
        story.append(Spacer(1, 0.2 * inch))

        # Original simple histograms (kept for quick overview)
        story.append(Paragraph("Distributions (Overview)", styles["h2"]))
        dist_bufs = []
        for c in numeric_stats[:6]:
            if c.name in df.columns:
                fig, ax = plt.subplots(figsize=(3.2, 2.0))
                ax.hist(df[c.name].dropna(), bins=25, color="#2e4a8f",
                        edgecolor="white", linewidth=0.4)
                ax.set_title(c.name, fontsize=8, fontweight="bold")
                ax.tick_params(labelsize=6)
                fig.tight_layout()
                b = io.BytesIO()
                fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
                plt.close(fig)
                b.seek(0)
                dist_bufs.append(b)
        story.extend(_two_col_grid(dist_bufs, 3.0 * inch, 1.9 * inch, W))
        story.append(PageBreak())

    # ── Categorical Statistics ────────────────────────────────────────────────
    cat_stats = [c for c in result.column_stats if c.dtype == "categorical"]
    if cat_stats:
        story.append(Paragraph("Categorical Column Statistics", styles["h1"]))
        story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
        header = ["Column", "Count", "Missing %", "Unique Values", "Top Value", "Top Freq"]
        cw = [1.6*inch, 0.7*inch, 0.8*inch, 1.0*inch, 1.6*inch, 0.8*inch]
        rows = [header] + [
            [c.name, f"{c.count:,}", f"{c.missing_pct}%",
             str(c.unique_count), str(c.top_value)[:25], str(c.top_freq)]
            for c in cat_stats
        ]
        story.append(_stat_table(rows, cw))
        story.append(Spacer(1, 0.25 * inch))

    # ── Correlations (bar chart + table) ──────────────────────────────────────
    if result.correlation_pairs:
        story.append(Paragraph("Correlation Analysis", styles["h1"]))
        story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
        corr_buf = _old_correlation_bar(result.correlation_pairs)
        if corr_buf:
            story.append(Image(corr_buf, width=6.0 * inch,
                               height=max(1.8, len(result.correlation_pairs[:8]) * 0.38) * inch))
            story.append(Spacer(1, 0.15 * inch))

        def strength(r: float) -> str:
            a = abs(r)
            if a >= 0.8: return "Very Strong"
            if a >= 0.6: return "Strong"
            if a >= 0.4: return "Moderate"
            if a >= 0.2: return "Weak"
            return "Negligible"

        header = ["Column A", "Column B", "Pearson r", "Strength"]
        cw = [2.0*inch, 2.0*inch, 1.2*inch, 1.5*inch]
        rows = [header] + [
            [p["col_a"], p["col_b"], f"{p['correlation']:.4f}", strength(p["correlation"])]
            for p in result.correlation_pairs
        ]
        story.append(_stat_table(rows, cw))

    # ══════════════════════════════════════════════════════════════════════════
    # NEW SECTIONS — appended at the end
    # ══════════════════════════════════════════════════════════════════════════

    if viz_charts:

        # ── Distribution + KDE ────────────────────────────────────────────────
        dist_kde = viz_charts.get("distributions", {})
        if dist_kde:
            story.append(PageBreak())
            story.append(Paragraph("Distribution Plots (Histogram + KDE)", styles["h1"]))
            story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
            story.append(Paragraph(
                "Each chart shows the data distribution as a histogram with a "
                "KDE curve overlaid. Dashed line = mean, dotted line = median.",
                styles["body"],
            ))
            story.append(Spacer(1, 0.1 * inch))
            bufs = list(dist_kde.values())
            story.extend(_two_col_grid(bufs, 3.2 * inch, 2.1 * inch, W))

        # ── Box Plots ─────────────────────────────────────────────────────────
        box_plots = viz_charts.get("box_plots", {})
        if box_plots:
            story.append(PageBreak())
            story.append(Paragraph("Box Plots — Outlier Visualisation", styles["h1"]))
            story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
            story.append(Paragraph(
                "Box shows the interquartile range (Q1–Q3). Whiskers extend to "
                "1.5× IQR. Orange dots are individual outliers.",
                styles["body"],
            ))
            story.append(Spacer(1, 0.1 * inch))
            bufs = list(box_plots.values())
            story.extend(_two_col_grid(bufs, 3.2 * inch, 1.6 * inch, W))

        # ── Correlation Heatmap ───────────────────────────────────────────────
        heatmap_buf = viz_charts.get("corr_heatmap")
        if heatmap_buf:
            story.append(PageBreak())
            story.append(Paragraph("Correlation Heatmap", styles["h1"]))
            story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
            story.append(Paragraph(
                "Pearson correlation coefficients for all numeric column pairs. "
                "Red = positive correlation, blue = negative. Only the lower triangle is shown.",
                styles["body"],
            ))
            story.append(Spacer(1, 0.1 * inch))
            story.append(Image(heatmap_buf, width=6.2 * inch, height=5.0 * inch))

        # ── Categorical Bar Charts ────────────────────────────────────────────
        cat_bar = viz_charts.get("cat_bar", {})
        if cat_bar:
            story.append(PageBreak())
            story.append(Paragraph("Categorical Columns — Top Value Counts", styles["h1"]))
            story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
            story.append(Paragraph(
                "Horizontal bar charts showing the top 10 most frequent values "
                "per categorical column.",
                styles["body"],
            ))
            story.append(Spacer(1, 0.1 * inch))
            bufs = list(cat_bar.values())
            story.extend(_two_col_grid(bufs, 3.2 * inch, 2.1 * inch, W))

        # ── Categorical Pie Charts ────────────────────────────────────────────
        cat_pie = viz_charts.get("cat_pie", {})
        if cat_pie:
            story.append(PageBreak())
            story.append(Paragraph("Categorical Columns — Value Distribution", styles["h1"]))
            story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
            story.append(Paragraph(
                "Pie charts showing the proportional distribution of the top 7 "
                "values per categorical column. Remaining values are grouped as 'Other'.",
                styles["body"],
            ))
            story.append(Spacer(1, 0.1 * inch))
            bufs = list(cat_pie.values())
            story.extend(_two_col_grid(bufs, 3.2 * inch, 2.6 * inch, W))


        # ── Multi-Variable Analysis ───────────────────────────────────────────
        multivar = viz_charts.get("multivar", {})
        if multivar:

            # Pairplot
            pairplot_buf = multivar.get("pairplot")
            if pairplot_buf:
                story.append(PageBreak())
                story.append(Paragraph("Scatter Plot Matrix (Pairplot)", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "Each cell shows the scatter plot between two numeric columns. "
                    "The diagonal shows the distribution (KDE) of each column. "
                    "Orange trend lines indicate direction of relationship.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(pairplot_buf, width=6.4 * inch, height=6.4 * inch))

            # Top correlated scatter plots
            scatter_plots = multivar.get("scatter_plots", {})
            if scatter_plots:
                story.append(PageBreak())
                story.append(Paragraph("Scatter Plots with Trend Lines", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "Scatter plots for the most strongly correlated numeric pairs. "
                    "The orange trend line is fitted using OLS regression. "
                    "r = Pearson correlation, p = significance.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                bufs = list(scatter_plots.values())
                labels = list(scatter_plots.keys())
                images = [Image(b, width=3.2 * inch, height=2.2 * inch) for b in bufs]
                for i in range(0, len(images), 2):
                    row = images[i:i+2]
                    while len(row) < 2:
                        row.append(Spacer(3.2 * inch, 2.2 * inch))
                    t = Table([row], colWidths=[W / 2] * 2)
                    t.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
                    story.append(t)
                    story.append(Spacer(1, 0.1 * inch))

            # Time series
            ts_buf = multivar.get("time_series")
            if ts_buf:
                story.append(PageBreak())
                story.append(Paragraph("Time Series Trend", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "Numeric columns plotted over time using the detected datetime column. "
                    "Shows trends, seasonality, and changes over the time period in the dataset.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(ts_buf, width=6.4 * inch, height=3.4 * inch))

            # Grouped bar
            gb_buf = multivar.get("grouped_bar")
            if gb_buf:
                story.append(PageBreak())
                story.append(Paragraph("Grouped Bar Chart", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "Average of the highest-variance numeric column broken down by "
                    "the first categorical column. Useful for spotting differences "
                    "across categories.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(gb_buf, width=5.5 * inch, height=3.0 * inch))

        # ── Advanced Analysis Charts ─────────────────────────────────────────
        if advanced_charts:

            # Anomaly detection
            anom_buf = advanced_charts.get("anomaly")
            if anom_buf:
                story.append(PageBreak())
                story.append(Paragraph("Anomaly Detection", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "Isolation Forest algorithm flagged rows that behave unusually "
                    "across all numeric columns. Left: score distribution (orange = anomalies). "
                    "Right: scatter of top two columns with anomalies marked as crosses.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(anom_buf, width=6.4 * inch, height=3.0 * inch))

            # Cluster analysis
            cl_buf = advanced_charts.get("clusters")
            cl_profile = advanced_charts.get("cluster_profile")
            if cl_buf:
                story.append(PageBreak())
                story.append(Paragraph("Cluster Analysis", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "K-Means clustering groups similar rows together. "
                    "Left: PCA projection coloured by cluster. "
                    "Right: cluster sizes.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(cl_buf, width=6.4 * inch, height=3.2 * inch))
                if cl_profile is not None and not cl_profile.empty:
                    story.append(Spacer(1, 0.15 * inch))
                    story.append(Paragraph("Cluster Profiles (mean values)", styles["h2"]))
                    cols_p  = ["Cluster"] + list(cl_profile.columns)
                    cw_p    = [1.2 * inch] + [
                        max(0.5 * inch, (W - 1.2 * inch) / len(cl_profile.columns))
                    ] * len(cl_profile.columns)
                    rows_p  = [cols_p] + [
                        [idx] + [str(v) for v in row]
                        for idx, row in zip(cl_profile.index, cl_profile.values.tolist())
                    ]
                    story.append(_stat_table(rows_p, cw_p))

            # Feature importance
            fi_buf = advanced_charts.get("feature_importance")
            if fi_buf:
                story.append(PageBreak())
                story.append(Paragraph("Feature Importance", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "Random Forest importance scores show which columns most strongly "
                    "predict the target variable. Top 3 are highlighted in dark blue.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(fi_buf, width=5.5 * inch, height=3.2 * inch))

            # Trend decomposition
            stl_buf = advanced_charts.get("decomposition")
            if stl_buf:
                story.append(PageBreak())
                story.append(Paragraph("Time Series Decomposition", styles["h1"]))
                story.append(HRFlowable(width=W, thickness=0.6, color=LIGHT_BLUE, spaceAfter=4))
                story.append(Paragraph(
                    "STL decomposition separates the time series into observed, "
                    "trend, seasonal, and residual components. "
                    "The trend shows the underlying direction; seasonality shows "
                    "recurring patterns; residuals show unexplained variation.",
                    styles["body"],
                ))
                story.append(Spacer(1, 0.1 * inch))
                story.append(Image(stl_buf, width=6.4 * inch, height=6.0 * inch))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 0.4 * inch))
    story.append(HRFlowable(width=W, thickness=0.4, color=colors.lightgrey))
    story.append(Paragraph(
        "Generated by Data Analysis Report Generator · AI summary powered by internal LLM",
        styles["small"],
    ))

    doc.build(story)
    return buf.getvalue()