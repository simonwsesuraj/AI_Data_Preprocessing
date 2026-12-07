import pandas as pd

def data_quality(df):

    #Number of rows and columns
    total_rows = len(df)
    total_columns =  len(df.columns)

    #Miissing Values
    missing_values = df.isnull().sum()
    total_missing = int(missing_values.sum())

    #Duplicate Values
    duplicate_rows = int(df.duplicated().sum())

    #Empty_colums
    empty_columns = df.columns[df.isnull().all()].tolist()

    #Column Info
    column_info = []

    for column in df.columns:
        missing_count = int(df[column].isnull().sum())

        missing_persentage = ((missing_count/total_rows)*100 if total_rows>0 else 0)

        d_type = str(df[column].dtype)

        unique_count = int(df[column].nunique())

        column_info.append(
            {
                "Column":column,
                "Data Type":d_type,
                "Missing Values":missing_count,
                "Missing (%)":missing_persentage,
                "Unique Values":unique_count,
                "Empty Column": "Yes" if column in empty_columns else "No"
            }
        )
    column_report =pd.DataFrame(column_info)


    return{
        "total_rows":total_rows,
        "total_columns":total_columns,
        "total_values":total_missing,
        "duplicate_rows":duplicate_rows,
        "empty_columns":empty_columns,
        "column_report":pd.DataFrame(column_info),
        "missing_values":missing_values
        }

