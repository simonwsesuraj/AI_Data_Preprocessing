
from io import BytesIO

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# --------------------------------
# 1. Export Dataset as CSV
# --------------------------------

def dataframe_to_csv(df):

    csv_data = df.to_csv(index=False)

    return csv_data.encode("utf-8-sig")


# --------------------------------
# 2. Export Dataset as Excel
# --------------------------------

def dataframe_to_excel(df):

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:

        df.to_excel(
            writer,
            index=False,
            sheet_name="Dataset"
        )

    return output.getvalue()


# --------------------------------
# 3. Generate PDF Report
# --------------------------------

def generate_pdf_report(df):

    output = BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm
    )

    styles = getSampleStyleSheet()

    content = []

    # Report title
    content.append(
        Paragraph(
            "AI Data Processing Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 15))

    # Dataset overview
    content.append(
        Paragraph(
            "1. Dataset Overview",
            styles["Heading2"]
        )
    )

    overview_data = [
        ["Metric", "Value"],
        ["Total Rows", str(len(df))],
        ["Total Columns", str(len(df.columns))],
        ["Missing Values", str(int(df.isnull().sum().sum()))],
        ["Duplicate Rows", str(int(df.duplicated().sum()))]
    ]

    overview_table = Table(
        overview_data,
        colWidths=[55 * mm, 45 * mm]
    )

    overview_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
        ])
    )

    content.append(overview_table)
    content.append(Spacer(1, 15))

    # Numerical statistics
    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        content.append(
            Paragraph(
                "2. Numerical Statistics",
                styles["Heading2"]
            )
        )

        summary = numeric_df.describe().round(2).T.reset_index()

        summary = summary.rename(
            columns={"index": "Column"}
        )

        summary_data = [
            [str(column) for column in summary.columns]
        ]

        for row in summary.itertuples(index=False, name=None):
            summary_data.append([
                str(value) for value in row
            ])

        summary_table = Table(
            summary_data,
            repeatRows=1
        )

        summary_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
            ])
        )

        content.append(summary_table)
        content.append(Spacer(1, 15))

    # Categorical information
    categorical_df = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    )

    if not categorical_df.empty:

        content.append(
            Paragraph(
                "3. Categorical Information",
                styles["Heading2"]
            )
        )

        for column in categorical_df.columns[:10]:

            counts = (
                categorical_df[column]
                .value_counts(dropna=False)
                .head(5)
            )

            content.append(
                Paragraph(
                    str(column),
                    styles["Heading3"]
                )
            )

            category_data = [["Value", "Count"]]

            for value, count in counts.items():
                category_data.append([
                    str(value)[:40],
                    str(count)
                ])

            category_table = Table(category_data)

            category_table.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("PADDING", (0, 0), (-1, -1), 5)
                ])
            )

            content.append(category_table)
            content.append(Spacer(1, 8))

    # Dataset preview
    content.append(
        Paragraph(
            "4. Dataset Preview (First 10 Rows)",
            styles["Heading2"]
        )
    )

    preview = df.iloc[:10, :6].copy()

    preview_data = [
        [str(column)[:20] for column in preview.columns]
    ]

    for row in preview.itertuples(index=False, name=None):
        preview_data.append([
            str(value)[:25] for value in row
        ])

    preview_table = Table(
        preview_data,
        repeatRows=1
    )

    preview_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 4),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")
        ])
    )

    content.append(preview_table)

    # Build PDF
    document.build(content)

    output.seek(0)

    return output.getvalue()
