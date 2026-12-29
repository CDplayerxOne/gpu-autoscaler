"""Prepare the Azure Conversation trace from the repository root."""
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv

from .aggregation import aggregate_requests, split_chronologically
from .loader import validate_data

SOURCE = Path("data/raw/AzureLLMInferenceTrace_conv_1week.csv")
SHA256 = "a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941"
OUTPUT = Path("data/processed")


def prepare():
    with SOURCE.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected Conversation CSV checksum. Check the release.")

    # Parse in bounded batches to avoid keeping millions of timestamp strings.
    types = {"TIMESTAMP": pa.timestamp("ns", tz="UTC"),
             "ContextTokens": pa.int32(), "GeneratedTokens": pa.int32()}
    batches = csv.open_csv(SOURCE, convert_options=csv.ConvertOptions(column_types=types))
    parts = []
    for batch in batches:
        part = batch.to_pandas()
        if not validate_data(part):
            raise ValueError("Invalid trace batch")
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    del parts
    print("Raw timestamps in order:", df.TIMESTAMP.is_monotonic_increasing, flush=True)
    if not df.TIMESTAMP.is_monotonic_increasing:
        df = df.sort_values("TIMESTAMP", kind="stable", ignore_index=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        stage = Path(tmp)
        for name, requests in zip(("train", "validation", "test"), split_chronologically(df)):
            minutes = aggregate_requests(requests)
            if (minutes.requests == 0).any():
                raise ValueError("Investigate empty minutes before treating them as idle")
            expected = [len(requests), requests.ContextTokens.sum(), requests.GeneratedTokens.sum()]
            if minutes.sum().tolist() != expected:
                raise ValueError("Request or token totals changed")
            path = stage / name
            path.mkdir()
            requests.to_parquet(path / "requests.parquet", index=False, compression="zstd")
            minutes.to_parquet(path / "minutes.parquet", compression="zstd")
            saved = pd.read_parquet(path / "requests.parquet")
            if not saved.equals(requests.reset_index(drop=True)):
                raise ValueError("Request round trip failed")
            del saved
            if not pd.read_parquet(path / "minutes.parquet").equals(minutes):
                raise ValueError("Minute round trip failed")
            print(name, minutes.index[0], len(minutes), "minutes verified", flush=True)
        if sum(len(pd.read_parquet(p)) for p in stage.glob("*/minutes.parquet")) != 10080:
            raise ValueError("Incomplete weekly coverage")
        for file in stage.glob("*/*.parquet"):
            dest = OUTPUT / file.relative_to(stage)
            dest.parent.mkdir(exist_ok=True)
            file.replace(dest)


if __name__ == "__main__":
    prepare()
