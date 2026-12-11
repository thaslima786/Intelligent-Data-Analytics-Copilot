
from io import BytesIO

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


def generate_pdf_report(df):

    """Generate a PDF report for the uploaded dataset."""

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    elements = []

    # Report title
    elements.append(
        Paragraph(
            "Intelligent Data Analytics Copilot",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            "Automated Dataset Analysis Report",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1, 20))

    # Dataset overview
    elements.append(
        Paragraph("1. Dataset Overview", styles["Heading1"])
    )

    overview_data = [
        ["Metric", "Value"],
        ["Total Rows", str(df.shape[0])],
        ["Total Columns", str(df.shape[1])],
        ["Missing Values", str(df.isnull().sum().sum())],
        ["Duplicate Rows", str(df.duplicated().sum())]
    ]

    overview_table = Table(overview_data)

    overview_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8)
        ])
    )

    elements.append(overview_table)
    elements.append(Spacer(1, 20))

    # Descriptive statistics
    elements.append(
        Paragraph("2. Descriptive Statistics", styles["Heading1"])
    )

    statistics = df.describe(include="all").fillna("-").round(2)

    statistics_data = [
        ["Statistic"] + [str(column) for column in statistics.columns]
    ]

    for index, row in statistics.iterrows():
        statistics_data.append(
            [str(index)] + [str(value) for value in row]
        )

    statistics_table = Table(
        statistics_data,
        repeatRows=1
    )

    statistics_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 5)
        ])
    )

    elements.append(statistics_table)
    elements.append(Spacer(1, 20))

    # Data quality
    elements.append(
        Paragraph("3. Data Quality Report", styles["Heading1"])
    )

    quality_data = [
        ["Column", "Data Type", "Missing", "Unique"]
    ]

    for column in df.columns:
        quality_data.append([
            str(column),
            str(df[column].dtype),
            str(df[column].isnull().sum()),
            str(df[column].nunique())
        ])

    quality_table = Table(
        quality_data,
        repeatRows=1
    )

    quality_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6)
        ])
    )

    elements.append(quality_table)

    # Generate PDF
    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()
