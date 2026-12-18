"""Downloadable reports (Excel and PDF)."""
from datetime import datetime
from io import BytesIO

import pandas as pd


def build_excel(sheets: dict) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 45)
    return buf.getvalue()


def build_pdf(title: str, filters_text: str, kpis: list[str], recs: list[str], purok_df: pd.DataFrame,
              synthetic: bool) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    st = getSampleStyleSheet()
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=40, rightMargin=40, topMargin=40, bottomMargin=40)
    el = [Paragraph(title, st["Title"]),
          Paragraph(f"Generated {datetime.now():%B %d, %Y %H:%M}", st["Normal"]), Spacer(1, 6)]
    if synthetic:
        el += [Paragraph("<b>NOTE: This report uses SYNTHETIC demo data. Do not use it for real decisions.</b>",
                         st["Normal"]), Spacer(1, 6)]
    el += [Paragraph(f"<b>Filters applied:</b> {filters_text}", st["Normal"]), Spacer(1, 10),
           Paragraph("Key figures", st["Heading2"])]
    el += [Paragraph(f"• {k}", st["Normal"]) for k in kpis]
    el += [Spacer(1, 10), Paragraph("Purok priority", st["Heading2"])]
    cols = ["priority_rank", "purok", "households", "high_risk", "high_risk_share_%", "priority_score"]
    data = [["Rank", "Purok", "Households", "High risk", "High risk %", "Score"]] + \
           purok_df[cols].astype(str).values.tolist()
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")),
                           ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    el += [t, Spacer(1, 10), Paragraph("Recommended actions", st["Heading2"])]
    el += [Paragraph(f"{i}. {r}", st["Normal"]) for i, r in enumerate(recs, 1)]
    doc.build(el)
    return buf.getvalue()
