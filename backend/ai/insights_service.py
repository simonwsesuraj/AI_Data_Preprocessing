
import pandas as pd

from backend.ai.llm_service import generate_response


def build_dataset_summary(df):

    # 1. Basic dataset information
    summary = []

    summary.append("DATASET OVERVIEW")
    summary.append(f"Rows: {len(df)}")
    summary.append(f"Columns: {len(df.columns)}")
    summary.append(
        f"Duplicate rows: {int(df.duplicated().sum())}"
    )
    summary.append(
        f"Total missing values: {int(df.isnull().sum().sum())}"
    )

    # 2. Column information
    summary.append("\nCOLUMN INFORMATION")

    for column in df.columns:
        summary.append(
            f"{column}: {df[column].dtype}"
        )

    # 3. Numerical analysis
    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        summary.append("\nNUMERICAL STATISTICS")

        statistics = numeric_df.describe().T

        summary.append(
            statistics.round(2).to_string()
        )

        # 4. Correlation analysis
        if len(numeric_df.columns) >= 2:

            summary.append("\nCORRELATION MATRIX")

            correlation = numeric_df.corr()

            summary.append(
                correlation.round(2).to_string()
            )

    # 5. Categorical analysis
    categorical_df = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    )

    if not categorical_df.empty:

        summary.append("\nCATEGORICAL VALUE COUNTS")

        for column in categorical_df.columns:

            counts = (
                categorical_df[column]
                .value_counts(dropna=False)
                .head(5)
            )

            summary.append(
                f"\n{column}:\n{counts.to_string()}"
            )

    return "\n".join(summary)


def generate_data_insights(df):

    # Build a summary from actual Python calculations
    dataset_summary = build_dataset_summary(df)

    # Create an instruction for the LLM
    prompt = f"""
You are a professional data analyst.

Analyze the following dataset summary.

DATASET SUMMARY:
{dataset_summary}

Provide your response using these sections:

1. Dataset Overview
2. Important Statistical Findings
3. Missing Data Observations
4. Relationships Between Numerical Columns
5. Categorical Data Observations
6. Potential Data Quality Issues
7. Practical Recommendations

IMPORTANT RULES:
- Use only the supplied statistics.
- Do not invent values or findings.
- Do not claim correlation proves causation.
- Clearly mention when information is insufficient.
- Use simple, beginner-friendly English.
- Distinguish measured findings from possible explanations.
"""

    # Send the prompt to the LLM
    response = generate_response(prompt)

    return response
