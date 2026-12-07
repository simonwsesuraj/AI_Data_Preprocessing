
import pandas as pd

from backend.ai.llm_service import generate_response


def build_context(df):

    context = []

    # 1. Dataset overview
    context.append("DATASET OVERVIEW")

    context.append(f"Total rows: {len(df)}")
    context.append(f"Total columns: {len(df.columns)}")

    context.append(
        f"Duplicate rows: {int(df.duplicated().sum())}"
    )

    context.append(
        f"Missing values: {int(df.isnull().sum().sum())}"
    )

    # 2. Column information
    context.append("\nCOLUMN INFORMATION")

    for column in df.columns:

        context.append(
            f"{column}: {df[column].dtype}"
        )

    # 3. Numerical statistics
    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:

        context.append("\nNUMERICAL STATISTICS")

        statistics = numeric_df.describe().T

        context.append(
            statistics.round(2).to_string()
        )

        # 4. Correlation
        if len(numeric_df.columns) >= 2:

            context.append("\nCORRELATION")

            correlation = numeric_df.corr()

            context.append(
                correlation.round(2).to_string()
            )

    # 5. Categorical information
    categorical_df = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    )

    if not categorical_df.empty:

        context.append("\nCATEGORICAL VALUE COUNTS")

        for column in categorical_df.columns:

            counts = (
                categorical_df[column]
                .value_counts(dropna=False)
                .head(10)
            )

            context.append(
                f"\n{column}:\n{counts.to_string()}"
            )

    # 6. Limited data preview
    context.append("\nFIRST 10 DATASET RECORDS")

    context.append(
        df.head(10).to_string(index=False)
    )

    return "\n".join(context)


def answer_dataset_question(
    df,
    question,
    chat_history=None
):

    if df is None or df.empty:
        raise ValueError("Please upload a non-empty dataset.")

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Build dataset information
    dataset_context = build_context(df)

    # Include recent conversation for context
    conversation = ""

    if chat_history:

        recent_messages = chat_history[-6:]

        for message in recent_messages:

            role = message["role"].upper()
            content = message["content"]

            conversation += (
                f"\n{role}: {content}"
            )

    # Build the prompt
    prompt = f"""
You are an AI Data Analysis Assistant.

Answer the user's questions using the supplied dataset information.

DATASET INFORMATION:
{dataset_context}

PREVIOUS CONVERSATION:
{conversation}

CURRENT USER QUESTION:
{question}

INSTRUCTIONS:

1. Use only the supplied dataset information.
2. Never invent statistics or records.
3. If the requested information is unavailable,
   clearly explain that.
4. Distinguish correlation from causation.
5. Explain technical concepts in simple English.
6. Use Markdown formatting where appropriate.
7. If a question requires examining records that
   are not included in the supplied preview,
   explain this limitation.
8. Do not claim to have executed Python code.

Provide a clear and useful answer.
"""

    # Generate the response
    response = generate_response(prompt)

    return response
