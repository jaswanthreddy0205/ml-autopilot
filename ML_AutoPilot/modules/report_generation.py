"""PDF project report."""
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate


def pdf_report(dataset, split, best, result, comparison):
    buffer, styles = BytesIO(), getSampleStyleSheet()
    lines = [f"Dataset: {dataset}", f"Problem: {split['problem']}, target: {split['target']}",
             f"Training rows: {len(split['X_train'])}, testing rows: {len(split['X_test'])}",
             f"Best model: {best}", f"Parameters: {result['params'] or 'defaults'}"]
    lines += [f"{k}: {v:.4f}" for k, v in result["metrics"].items()]
    lines.append("All models")
    for row in comparison.to_dict("records"):
        lines.append(", ".join(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                               for k, v in row.items()))
    story = [Paragraph("ML AutoPilot report", styles["Title"])]
    story += [Paragraph(escape(line), styles["Normal"]) for line in lines]
    SimpleDocTemplate(buffer).build(story)
    return buffer.getvalue()
