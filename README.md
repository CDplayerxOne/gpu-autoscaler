# GPU Autoscaler

Can a forecast help an inference service start GPUs early enough to keep queues short while spending less than a reactive policy?

This project will replay recorded LLM requests in a CPU-only simulation. The goal is to find the lowest simulated GPU cost among policies that start processing **at least 95% of requests within five seconds of arrival**. The five seconds measure time in the queue, excluding inference time.

**Project status** — The Python environment and smoke tests are in place. Trace replay, scaling policies, and benchmarks are planned. There are no performance results yet.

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

Expect **2 passed**. The [smoke tests](tests/test_environment.py) create a Plotly chart, advance a SimPy clock, round-trip a pandas table through Parquet, and check a linear regression prediction.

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

## Local data

Create these directories as needed. [Git ignores](.gitignore) their contents.

| Directory | Contents |
| --- | --- |
| `data/raw/` | Original request traces |
| `data/processed/` | Cleaned requests and aggregated Parquet tables |
| `artifacts/` | Fitted models and other generated outputs |
