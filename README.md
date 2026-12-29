# GPU Autoscaler

Can a forecast help an inference service start GPUs early enough to keep queues short while spending less than a reactive policy?

This project will replay recorded LLM requests in a CPU-only simulation. The goal is to find the lowest simulated GPU cost among policies that start processing **at least 95% of requests within five seconds of arrival**. The five seconds measure time in the queue, excluding inference time.

**Project status** — Trace preparation and [training-data exploration](notebooks/01_exploration.ipynb) are complete. Simulation, scaling policies and benchmarks are planned.

## Quick start

Use Python 3.14 and run the commands from the repository root. The first install needs internet access. The tests use synthetic data and require no GPU, cloud account, or downloaded traces.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --group dev .
.\.venv\Scripts\python.exe -m pytest -q
```

### macOS and Linux

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --group dev .
.venv/bin/python -m pytest -q
```

The [smoke tests](tests/test_environment.py) check the environment. [Data tests](tests/test_data.py) check chronological splits and aggregation.

The commands use the virtual environment directly. To open JupyterLab, run `.\.venv\Scripts\python.exe -m jupyterlab` on Windows or `.venv/bin/python -m jupyterlab` on macOS and Linux.

## Planned experiment

GPU startup takes time. A reactive controller can see a queue growing while new GPUs are still starting. A forecast could bring those GPUs online before a burst, but an overestimate would leave paid capacity idle.

Each policy will face the same request arrivals, GPU limits, and startup delay.

| Policy | How it chooses capacity |
| --- | --- |
| Static | Keeps a fixed number of GPUs online. |
| Reactive | Adjusts capacity in response to current demand and queued work. |
| Moving average | Estimates upcoming demand from a rolling average of recent work. |
| Predictive | Uses a trained model to forecast the GPU time needed in the next window. |

The simulator will use one first-in, first-out queue. Each GPU will handle one request at a time and accrue cost from startup through shutdown. This simplifies serving behavior by excluding batching and memory constraints.

To keep the comparison fair, training, validation, and test periods will follow chronological order. Controllers will see only information available at decision time. The final comparison will report simulated cost and the share of requests that exceed the five-second target on held-out traffic.

## Dataset and attribution

This project uses the Conversation trace from Microsoft's [Azure LLM Inference Dataset 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md), distributed under [Creative Commons Attribution 4.0 International](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). We parse timestamps in UTC, preserve simultaneous requests, split the trace by elapsed time and aggregate counts and tokens by minute. GPU throughput, cost and startup times are simulation assumptions.

Please cite the accompanying paper when using the trace. Jovan Stojkovic, Chaojie Zhang, Íñigo Goiri, Josep Torrellas and Esha Choukse. [DynamoLLM: Designing LLM Inference Clusters for Performance and Energy Efficiency](https://arxiv.org/abs/2408.00741). IEEE International Symposium on High-Performance Computer Architecture (HPCA), 2025.

## Prepare the trace

1. Download the [Conversation CSV](https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv) to `data/raw/AzureLLMInferenceTrace_conv_1week.csv`.
2. From the repository root run `.\.venv\Scripts\python.exe -m src.data.prepare` on Windows or `.venv/bin/python -m src.data.prepare` on macOS or Linux. This checks the local reference SHA-256 digest `a0cc9b969a9bbf0fd811802cbf4323edd3a209ace791e3799ad4f9207f213941`, validates coverage and replaces the six generated tables after checking their contents.
3. Open the exploration notebook using the project environment. Keep test outcomes sealed until the final benchmark.

Each directory under `data/processed/` contains `requests.parquet` for replay and `minutes.parquet` for forecasting. Ranges include the start and exclude the end. All times are UTC in May 2024.

| Directory | Start | End | Minutes |
| --- | --- | --- | ---: |
| `train/` | May 12 00:00 | May 16 04:48 | 6,048 |
| `validation/` | May 16 04:48 | May 17 14:24 | 2,016 |
| `test/` | May 17 14:24 | May 19 00:00 | 2,016 |

For a quick development replay, select May 16 from 01:40 to 01:55 UTC in training requests. This preserves the spacing of 48,319 arrivals around a traffic spike. Derive other resolutions, work estimates and forecast labels as needed. Generated lengths remain private to replay until completion.

## Local data

Create these directories as needed. [Git ignores](.gitignore) their contents.

| Directory | Contents |
| --- | --- |
| `data/raw/` | Original request traces |
| `data/processed/` | Cleaned requests and aggregated Parquet tables |
| `artifacts/` | Fitted models and other generated outputs |
