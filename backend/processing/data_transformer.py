
import pandas as pd

def rename_column(df, old_name, new_name):

    transformed_df = df.copy()

    if old_name not in transformed_df.columns:
        raise ValueError("Column does not exist.")

    if not new_name or not new_name.strip():
        raise ValueError("New column name cannot be empty.")

    if new_name in transformed_df.columns and new_name != old_name:
        raise ValueError("Column name already exists.")

    transformed_df = transformed_df.rename(
        columns={old_name: new_name}
    )

    return transformed_df

def remove_column(df, column):

    transformed_df = df.copy()

    if column not in transformed_df.columns:
        raise ValueError("Column does not exist.")

    transformed_df = transformed_df.drop(
        columns=[column]
    )

    return transformed_df

def convert_column_type(df, column, data_type):

    transformed_df = df.copy()

    if column not in transformed_df.columns:
        raise ValueError("Column does not exist.")

    try:

        if data_type == "Integer":
            transformed_df[column] = pd.to_numeric(
                transformed_df[column],
                errors="raise"
            ).astype("Int64")

        elif data_type == "Float":
            transformed_df[column] = pd.to_numeric(
                transformed_df[column],
                errors="raise"
            )

        elif data_type == "String":
            transformed_df[column] = (
                transformed_df[column].astype("string")
            )

        elif data_type == "DateTime":
            transformed_df[column] = pd.to_datetime(
                transformed_df[column],
                errors="raise"
            )

        else:
            raise ValueError("Unsupported data type.")

    except Exception as error:
        raise ValueError(
            f"Unable to convert column: {error}"
        )

    return transformed_df

def create_calculated_column(
    df,
    new_column,
    column1,
    operation,
    column2=None,
    constant=None
):

    transformed_df = df.copy()

    if not new_column or not new_column.strip():
        raise ValueError("New column name cannot be empty.")

    if new_column in transformed_df.columns:
        raise ValueError("Column already exists.")

    if column1 not in transformed_df.columns:
        raise ValueError("First column does not exist.")

    if not pd.api.types.is_numeric_dtype(
        transformed_df[column1]
    ):
        raise ValueError("First column must be numerical.")

    if operation in ["Add", "Subtract", "Multiply", "Divide"]:

        if column2 not in transformed_df.columns:
            raise ValueError("Second column does not exist.")

        if not pd.api.types.is_numeric_dtype(
            transformed_df[column2]
        ):
            raise ValueError("Second column must be numerical.")

        if operation == "Add":
            result = transformed_df[column1] + transformed_df[column2]

        elif operation == "Subtract":
            result = transformed_df[column1] - transformed_df[column2]

        elif operation == "Multiply":
            result = transformed_df[column1] * transformed_df[column2]

        elif operation == "Divide":

            if (transformed_df[column2] == 0).any():
                raise ValueError(
                    "Division by zero is not allowed."
                )

            result = transformed_df[column1] / transformed_df[column2]

    elif operation == "Add Constant":

        if constant is None:
            raise ValueError("Enter a numerical constant.")

        result = transformed_df[column1] + constant

    else:
        raise ValueError("Invalid operation.")

    transformed_df[new_column] = result

    return transformed_df

def filter_dataset(
    df,
    column,
    condition,
    value
):

    if column not in df.columns:
        raise ValueError("Column does not exist.")

    series = df[column]

    if condition == "Equals":
        mask = series == value

    elif condition == "Not Equals":
        mask = series != value

    elif condition == "Greater Than":
        mask = series > value

    elif condition == "Less Than":
        mask = series < value

    elif condition == "Contains":

        mask = series.astype("string").str.contains(
            str(value),
            case=False,
            na=False,
            regex=False
        )

    else:
        raise ValueError("Invalid filter condition.")

    return df.loc[mask].copy().reset_index(drop=True)

def sort_dataset(
    df,
    column,
    ascending=True
):

    if column not in df.columns:
        raise ValueError("Column does not exist.")

    transformed_df = df.copy()

    transformed_df = transformed_df.sort_values(
        by=column,
        ascending=ascending,
        na_position="last"
    )

    return transformed_df.reset_index(drop=True)