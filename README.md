# benchmark-cache

A pip-installable Python package that benchmarks function calls across parameter combinations and stores results in a local SQLite cache file.

## Features

- Resumable benchmark runs via a SQLite cache file.
- Iterates over all combinations of parameter values.
- Runs each combination for `n_iterations`.
- Stores results immediately after each execution.
- Shows execution progress with `tqdm`.
- Optional parallel execution (`parallel=False` by default).
- Skips already executed combinations + iteration indices on restart.

## Install (editable)

```bash
pip install -e .
```

## Quick Start

```python
from benchmark_cache import Benchmark


def add(a, b):
    return a + b

bench = Benchmark("cache.db")
summary = bench.run(
    func=add,
    parameters={"a": [1, 2, 3], "b": [4, 5, 6]},
    n_iterations=10,
    parallel=False,
)

print(summary)

df = bench.dataframe()
print(df.head())
```

If the process crashes and you run it again with the same function + parameters + iteration count, already completed executions are skipped.

## Data Schema

Each `benchmark_runs` row contains:

- `function_name`
- `params_json`
- `param_<param_name>` for each parameter when the value is a string/number (otherwise `null`)
- `result_json`
- `result`
- `duration_seconds`
- `iteration`
- `started_at_utc`
- `success`
- `error_type`
- `error_message`
