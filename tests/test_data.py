import pandas as pd
import pytest

from data.aggregation import aggregate_requests, split_chronologically
from data.loader import clean_data, validate_data


def trace(minutes):
    return pd.DataFrame({
        "TIMESTAMP": pd.Timestamp("2024-05-12", tz="UTC") + pd.to_timedelta(minutes, unit="min"),
        "ContextTokens": range(1, len(minutes) + 1),
        "GeneratedTokens": 2,
    })


def test_elapsed_time_split_keeps_ties_and_boundaries():
    df = trace([0, 0, 0, 0, 0, 0, 0, 5, 6, 6, 7, 8, 9])
    train, validation, test = split_chronologically(df)
    assert [len(train), len(validation), len(test)] == [8, 3, 2]
    assert validation.TIMESTAMP.min().minute == 6
    assert test.TIMESTAMP.min().minute == 8
    pd.testing.assert_frame_equal(pd.concat([train, validation, test]), df)


def test_replay_order_and_minute_totals():
    df = clean_data(trace([2, 0, 0]))
    assert df.ContextTokens.tolist() == [2, 3, 1]
    minutes = aggregate_requests(df)
    assert minutes.requests.tolist() == [2, 0, 1]
    assert minutes.sum().tolist() == [3, 6, 6]


def test_reject_empty_and_unsorted_inputs():
    assert not validate_data(trace([]))
    with pytest.raises(ValueError):
        split_chronologically(trace([9, 0]))
