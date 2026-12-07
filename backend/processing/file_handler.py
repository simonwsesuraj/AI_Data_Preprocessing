import pandas as pd

def load_dataset(uploaded_file):
    file_name = uploaded_file.name.lower()

    try:
        if file_name.endswith(".xlsx"):
            df = pd.read_excel(uploaded_file)
        elif file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            raise ValueError(
                "Unsupported file format"
            )

        return df
    except Exception as error:
        raise ValueError("" \
        f"Unable to read dataset:{error}")
