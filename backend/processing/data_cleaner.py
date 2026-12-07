
import pandas as pd


def data_cleaner(
    df,
    remove_empty_columns=False,
    remove_duplicate_rows=False,
    remove_missing_rows=False,
    numeric_strategy="None",
    text_strategy="None",
    custom_text="Unknown"
):

    # Create a copy of original dataset
    cleaned_df = df.copy()

    # Store original dataset information
    original_rows = len(cleaned_df)
    original_columns = len(cleaned_df.columns)

    # Cleaning report
    cleaned_report = {}

    # =====================================
    # 1. REMOVE COMPLETELY EMPTY COLUMNS
    # =====================================

    if remove_empty_columns:

        empty_columns = cleaned_df.columns[
            cleaned_df.isnull().all()
        ].tolist()

        cleaned_df = cleaned_df.drop(
            columns=empty_columns
        )

        cleaned_report["Removed Empty Columns"] = len(empty_columns)

    else:

        cleaned_report["Removed Empty Columns"] = 0

    # =====================================
    # 2. REMOVE DUPLICATE ROWS
    # =====================================

    if remove_duplicate_rows:

        before = len(cleaned_df)

        cleaned_df = cleaned_df.drop_duplicates()

        removed = before - len(cleaned_df)

        cleaned_report["Removed Duplicates"] = removed

    else:

        cleaned_report["Removed Duplicates"] = 0

    # =====================================
    # 3. HANDLE NUMERICAL MISSING VALUES
    # =====================================

    numeric_columns = cleaned_df.select_dtypes(
        include="number"
    ).columns

    numeric_filled = 0

    for column in numeric_columns:

        missing_count = cleaned_df[column].isnull().sum()

        if missing_count == 0:
            continue

        # Mean replacement
        if numeric_strategy == "Mean":

            value = cleaned_df[column].mean()

        # Median replacement
        elif numeric_strategy == "Median":

            value = cleaned_df[column].median()

        # Mode replacement
        elif numeric_strategy == "Mode":

            modes = cleaned_df[column].mode()

            if modes.empty:
                continue

            value = modes.iloc[0]

        # Zero replacement
        elif numeric_strategy == "Zero":

            value = 0

        else:

            continue

        # Fill missing values only if replacement is valid
        if pd.notna(value):

            cleaned_df[column] = cleaned_df[column].fillna(value)

            numeric_filled += missing_count

    cleaned_report["Numerical Values Filled"] = int(numeric_filled)

    # =====================================
    # 4. HANDLE TEXT MISSING VALUES
    # =====================================

    text_columns = cleaned_df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    text_filled = 0

    for column in text_columns:

        missing_count = cleaned_df[column].isnull().sum()

        if missing_count == 0:
            continue

        # Mode replacement
        if text_strategy == "Mode":

            modes = cleaned_df[column].mode()

            if modes.empty:
                continue

            value = modes.iloc[0]

        # Custom text replacement
        elif text_strategy == "Custom":

            value = custom_text

        else:

            continue

        cleaned_df[column] = cleaned_df[column].fillna(value)

        text_filled += missing_count

    cleaned_report["Text Values Filled"] = int(text_filled)

    # =====================================
    # 5. REMOVE REMAINING MISSING ROWS
    # =====================================

    if remove_missing_rows:

        before = len(cleaned_df)

        cleaned_df = cleaned_df.dropna()

        removed = before - len(cleaned_df)

        cleaned_report["Removed Missing Rows"] = removed

    else:

        cleaned_report["Removed Missing Rows"] = 0

    # =====================================
    # 6. RESET DATASET INDEX
    # =====================================

    cleaned_df = cleaned_df.reset_index(drop=True)

    # =====================================
    # 7. FINAL CLEANING REPORT
    # =====================================

    cleaned_report["Original Rows"] = original_rows

    cleaned_report["Final Rows"] = len(cleaned_df)

    cleaned_report["Original Columns"] = original_columns

    cleaned_report["Final Columns"] = len(cleaned_df.columns)

    cleaned_report["Remaining Missing Values"] = int(
        cleaned_df.isnull().sum().sum()
    )

    # Return cleaned dataset and report
    return cleaned_df, cleaned_report
