
import csv
from pathlib import Path
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ---------------- PATHS ----------------

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- CSV GENERATOR ----------------

def generate_csv(filename, headers, records):

    file_path = REPORT_DIR / filename

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=headers,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"CSV generated: {file_path}")

    return file_path


# ---------------- WORKER REPORT ----------------

def generate_worker_report(records):

    headers = [
        "timestamp",
        "worker_id",
        "status"
    ]

    return generate_csv(
        "worker_detection_report.csv",
        headers,
        records
    )


# ---------------- PPE COMPLIANCE REPORT ----------------

def generate_ppe_report(records):

    headers = [
        "timestamp",
        "worker_id",
        "helmet",
        "safety_vest",
        "gloves",
        "glasses",
        "compliance_status"
    ]

    return generate_csv(
        "ppe_compliance_report.csv",
        headers,
        records
    )


# ---------------- MISSING PPE REPORT ----------------

def generate_alert_report(records):

    headers = [
        "timestamp",
        "worker_id",
        "missing_ppe",
        "alert_type",
        "status"
    ]

    return generate_csv(
        "missing_ppe_alerts.csv",
        headers,
        records
    )


# ---------------- RESTRICTED ZONE REPORT ----------------

def generate_zone_report(records):

    headers = [
        "timestamp",
        "worker_id",
        "zone_name",
        "alert_type",
        "status"
    ]

    return generate_csv(
        "restricted_zone_violations.csv",
        headers,
        records
    )


# ---------------- PDF REPORT ----------------

def generate_pdf_report(
    total_workers,
    compliant_workers,
    workers_needing_review,
    missing_ppe_alerts,
    zone_violations
):

    file_path = REPORT_DIR / "SafeSite_Safety_Report.pdf"

    document = SimpleDocTemplate(
        str(file_path),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=45,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#172B4D"),
        fontSize=23,
        spaceAfter=12
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        alignment=TA_CENTER,
        textColor=colors.grey,
        fontSize=10,
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#2463EB"),
        spaceBefore=15,
        spaceAfter=10
    )

    story = []

    # Title
    story.append(
        Paragraph("SAFESITE", title_style)
    )

    story.append(
        Paragraph(
            "AI-Powered Workplace Safety Monitoring Report",
            subtitle_style
        )
    )

    story.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y, %H:%M:%S')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 20))

    # Summary
    story.append(
        Paragraph("1. Safety Summary", heading_style)
    )

    summary_data = [
        ["Metric", "Value"],
        ["Total Workers", str(total_workers)],
        ["Compliant Workers", str(compliant_workers)],
        ["Workers Needing Review", str(workers_needing_review)],
        ["Potential Missing PPE Alerts", str(missing_ppe_alerts)],
        ["Restricted-Zone Violations", str(zone_violations)]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[300, 150]
    )

    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#172B4D")),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("BACKGROUND", (0, 1), (-1, -1),
             colors.HexColor("#F3F6FB")),

            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),

            ("PADDING", (0, 0), (-1, -1), 9),

            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

            ("ALIGN", (1, 1), (1, -1), "CENTER")
        ])
    )

    story.append(summary_table)

    # PPE requirements
    story.append(
        Paragraph("2. Required Protective Equipment", heading_style)
    )

    ppe_data = [
        ["Equipment", "Purpose"],
        ["Helmet", "Head protection"],
        ["Safety Vest", "High visibility"],
        ["Gloves", "Hand protection"],
        ["Glasses", "Eye protection"]
    ]

    ppe_table = Table(
        ppe_data,
        colWidths=[180, 270]
    )

    ppe_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#2463EB")),

            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),

            ("PADDING", (0, 0), (-1, -1), 9)
        ])
    )

    story.append(ppe_table)

    # Important note
    story.append(
        Paragraph("3. Review and Recommendations", heading_style)
    )

    story.append(
        Paragraph(
            "Potential PPE violations and restricted-zone events "
            "should be reviewed by an authorized safety officer. "
            "A missing detection does not necessarily prove that "
            "protective equipment is absent. Camera angle, distance, "
            "occlusion and model confidence can affect detection.",
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 20))

    story.append(
        Paragraph(
            "Generated by SafeSite AI Workplace Safety Monitoring System.",
            subtitle_style
        )
    )

    document.build(story)

    print(f"PDF generated: {file_path}")

    return file_path


# ---------------- TEST DATA ----------------

if __name__ == "__main__":

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    # Example records for testing only
    worker_records = [
        {
            "timestamp": timestamp,
            "worker_id": 1,
            "status": "Detected"
        }
    ]

    ppe_records = [
        {
            "timestamp": timestamp,
            "worker_id": 1,
            "helmet": "Detected",
            "safety_vest": "Detected",
            "gloves": "Review",
            "glasses": "Detected",
            "compliance_status": "Needs Human Review"
        }
    ]

    alert_records = [
        {
            "timestamp": timestamp,
            "worker_id": 1,
            "missing_ppe": "gloves",
            "alert_type": "Needs Human Review",
            "status": "Pending Review"
        }
    ]

    zone_records = [
        {
            "timestamp": timestamp,
            "worker_id": 1,
            "zone_name": "Restricted Area",
            "alert_type": "Potential Zone Entry",
            "status": "Pending Review"
        }
    ]

    # Generate CSV files
    generate_worker_report(worker_records)
    generate_ppe_report(ppe_records)
    generate_alert_report(alert_records)
    generate_zone_report(zone_records)

    # Generate PDF
    generate_pdf_report(
        total_workers=1,
        compliant_workers=0,
        workers_needing_review=1,
        missing_ppe_alerts=1,
        zone_violations=1
    )

    print("\nAll test reports generated successfully!")
