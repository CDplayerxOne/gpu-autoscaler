import pandas as pd


def load_data(file_path, nrows=None):
    """
    Load data from a CSV file into a pandas DataFrame.

    Parameters:
    file_path (str): The path to the CSV file.

    Returns:
    pd.DataFrame: A DataFrame containing the loaded data.
    """
    return pd.read_csv(file_path, nrows=nrows)


def validate_data(df):
    """
    Validate the DataFrame to ensure it includes the required columns and has valid data and no missing values.

    Parameters:
    df (pd.DataFrame): The DataFrame to validate.

    Returns:
    bool: True if the DataFrame is valid, False otherwise.
    """
    if df is None or df.empty:
        return False

    # Check required columns
    required_columns = {"TIMESTAMP", "ContextTokens", "GeneratedTokens"}

    # Check if required columns are present
    if not required_columns.issubset(df.columns):
        return False

    # Check missing values
    # first .any() checks for missing values in each column, second .any() checks if any column has missing values
    if df.isna().any().any():
        return False

    # Check valid timestamps
    timestamps = pd.to_datetime(
        df["TIMESTAMP"], utc=True, format="mixed", errors="coerce"
    )

    if timestamps.isna().any():
        return False

    # Check token counts
    for column in ["ContextTokens", "GeneratedTokens"]:
        # Convert to numeric and coerce errors to NaN
        tokens = pd.to_numeric(df[column], errors="coerce")

        if tokens.isna().any() or (tokens < 0).any() or (tokens % 1 != 0).any():
            return False

    return True


def clean_data(df):
    """
    Clean the DataFrame by adjusting the TIMESTAMP column to be a datetime, and sorting by it and setting the index.

    Parameters:
    df (pd.DataFrame): The DataFrame to clean.

    Returns:
    pd.DataFrame: A cleaned DataFrame.
    """
    df = df.copy()

    # change TIMESTAMP column to datetime
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], utc=True, format="mixed")

    return df.sort_values(by="TIMESTAMP", kind="stable").reset_index(drop=True)


def load_processed(file_path):
    """
    Load processed data from a parquet file into a pandas DataFrame.

    Parameters:
    file_path (str): The path to the parquet file.

    Returns:
    pd.DataFrame: A DataFrame containing the loaded data.
    """
    try:
        data = pd.read_parquet(file_path)
        return data
    except Exception as e:
        print(f"Error loading processed data from {file_path}: {e}")
        return None
