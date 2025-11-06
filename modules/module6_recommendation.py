# modules/module6_recommendation.py
"""
Module 6: Recommendation & Report Generation
- Format human readable recommendations
- Export a PDF report (lightweight)
"""

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

def format_recommendation(decision):
    conf = decision.get("confidence", 0)
    principle = decision.get("principle", "")
    resolved_by = decision.get("resolved_by", "")
    resolved_clause = decision.get("resolved_clause", "")
    explanation = decision.get("explanation", "")
    conflict = decision.get("conflict", {})
    company_clause = conflict.get("company_clause", "")
    law_clause = conflict.get("law_clause", "")
    return {
        "summary": f"Follow clause from: {resolved_by}",
        "principle": principle,
        "confidence": conf,
        "company_clause": company_clause,
        "law_clause": law_clause,
        "resolved_clause": resolved_clause,
        "resolved_by": resolved_by,
        "explanation": explanation
    }

def generate_report(recommendations, output_path="outputs/reports/conflict_report.pdf"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    c = canvas.Canvas(output_path, pagesize=letter)
    width, height = letter
    y = height - 40
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "Conflict Resolution Report")
    y -= 30
    c.setFont("Helvetica", 10)
    for idx, rec in enumerate(recommendations, 1):
        if y < 120:
            c.showPage()
            y = height - 40
        c.drawString(40, y, f"{idx}. Summary: {rec['summary']}")
        y -= 14
        # Show applied principle (fallback to legacy 'reason' field if present)
        reason_text = rec.get('principle', rec.get('reason', ''))
        c.drawString(60, y, f"Reason: {reason_text}")
        y -= 14
        c.drawString(60, y, f"Confidence: {rec['confidence']}")
        y -= 14
        c.drawString(60, y, "Company Clause:")
        y -= 12
        for line in rec['company_clause'].splitlines():
            c.drawString(80, y, line[:90])
            y -= 12
        c.drawString(60, y, "Law Clause:")
        y -= 12
        for line in rec['law_clause'].splitlines():
            c.drawString(80, y, line[:90])
            y -= 12
        y -= 8
    c.save()
    return output_path
