import pandas as pd
def statistical_analysis(df):

    numerical_df = df.select_dtypes(include="number")
    categorical_df = df.select_dtypes(include=["string",'category','object'])

    #-----------------
    #Numerical Summary
    #------------------
    numerical_summary = numerical_df.describe().T

    if not numerical_df.empty:
        numerical_summary["Median"] = numerical_df.median()
        numerical_summary["Mode"] = numerical_df.mode().iloc[0]
        numerical_summary["variance"] = numerical_df.var()

    if len(numerical_df)>=2:
        correlation = numerical_df.corr()
    else:
        correlation =  pd.DataFrmae

    #-------------------------
    #Categorical Summary
    #--------------------------
    categorical_sumary = {}

    for column in categorical_df.columns:
        categorical_sumary[column] = (categorical_df[column].value_counts().head(10))

    return {
        "numerical_summary":numerical_summary,
        "correlation":correlation,
        "categorical_summary":categorical_sumary,
        "numerical_column":list(numerical_df.columns),
        "categorical_columns":list(categorical_df.columns)
    }

    