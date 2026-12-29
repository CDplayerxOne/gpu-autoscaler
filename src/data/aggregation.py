import pandas as pd


def aggregate_requests(df, freq="1min"):
    """
    Group arrivals by time interval and sum both token columns.

    Parameters:
    df (pd.DataFrame): The DataFrame to aggregate.
    freq (str): Pandas resampling frequency.

    Returns:
    pd.DataFrame: An aggregated DataFrame.
    """
    return (
        df.set_index("TIMESTAMP")
        .resample(freq)
        .agg(
            requests=("ContextTokens", "size"),
            input_tokens=("ContextTokens", "sum"),
            output_tokens=("GeneratedTokens", "sum"),
        )
    )


def split_chronologically(df, train_size=0.6, validate_size=0.2):
    """Split sorted requests at elapsed-time boundaries on the minute grid."""
    if not 0 < train_size < train_size + validate_size < 1:
        raise ValueError("All three partitions need positive fractions")

    ts = df["TIMESTAMP"]

    if ts.empty or not ts.is_monotonic_increasing:
        raise ValueError("Expected nonempty, sorted request timestamps")

    start = ts.iloc[0].floor("min")

    minutes = int((ts.iloc[-1].floor("min") - start) / pd.Timedelta(minutes=1)) + 1

    edges = [
        start + pd.Timedelta(minutes=round(minutes * fraction))
        for fraction in (train_size, train_size + validate_size)
    ]

    i, j = ts.searchsorted(edges)

    if not 0 < i < j < len(df):
        raise ValueError("Empty partition. Check coverage and split fractions.")

    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]


def calculate_work(df, alpha, beta):
    """
    Calculate the work done in terms of input and output tokens.

    Parameters:
    df (pd.DataFrame): The DataFrame containing the data.
    alpha (float): The weight for input tokens.
    beta (float): The weight for output tokens.

    Returns:
    pd.DataFrame: A DataFrame with the calculated work.
    """
    if df is None:
        return None

    df = df.copy()

    df["work"] = alpha * df["input_tokens"] + beta * df["output_tokens"]

    return df
