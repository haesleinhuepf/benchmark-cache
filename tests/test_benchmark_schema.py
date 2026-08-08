from __future__ import annotations

import sqlite3

import pandas as pd

from benchmark_cache import Benchmark


def test_run_uses_progress_bar(tmp_path, monkeypatch) -> None:
    cache_file = tmp_path / "cache.db"
    progress_calls: list[dict[str, object]] = []

    class ProgressWrapper:
        def __init__(self, iterable, **kwargs):
            self._iterable = list(iterable)
            progress_calls.append(kwargs)

        def __iter__(self):
            return iter(self._iterable)

    monkeypatch.setattr("benchmark_cache.benchmark.tqdm", ProgressWrapper)

    def fn(a):
        return a

    bench = Benchmark(cache_file)
    bench.run(fn, parameters={"a": [1, 2]}, n_iterations=1)

    assert progress_calls == [{"total": 2, "desc": "Benchmarking", "unit": "run"}]


def test_cache_contains_scalar_param_columns_and_result(tmp_path) -> None:
    cache_file = tmp_path / "cache.db"

    def fn(a, b, label, payload):
        return a + b

    bench = Benchmark(cache_file)
    bench.run(
        fn,
        parameters={
            "a": [1],
            "b": [2.5],
            "label": ["ok"],
            "payload": [["not", "scalar"]],
        },
        n_iterations=1,
    )

    with sqlite3.connect(cache_file) as connection:
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(benchmark_runs)").fetchall()
        }
        row = connection.execute(
            "SELECT param_a, param_b, param_label, param_payload, result FROM benchmark_runs LIMIT 1"
        ).fetchone()

    assert row is not None
    param_a, param_b, param_label, param_payload, result = row

    assert "result" in columns
    assert "result_repr" not in columns

    assert "param_a" in columns
    assert "param_b" in columns
    assert "param_label" in columns
    assert "param_payload" in columns

    assert param_a == 1
    assert param_b == 2.5
    assert param_label == "ok"
    assert param_payload is None
    assert result == "3.5"


def test_sqlite_cache_is_supported(tmp_path) -> None:
    cache_file = tmp_path / "cache.sqlite"

    def fn(a):
        return a + 1

    bench = Benchmark(cache_file)
    summary = bench.run(fn, parameters={"a": [1]}, n_iterations=1)

    assert summary.executed == 1
    assert summary.skipped == 0

    with sqlite3.connect(cache_file) as connection:
        rows = connection.execute("SELECT function_name, result FROM benchmark_runs").fetchall()

    assert len(rows) == 1
    assert rows[0][0] == "fn"
    assert rows[0][1] == "2"


def test_second_run_skips_existing_cached_rows(tmp_path) -> None:
    cache_file = tmp_path / "cache.db"

    def fn(a):
        return a * 2

    bench = Benchmark(cache_file)
    first = bench.run(fn, parameters={"a": [2]}, n_iterations=2)
    second = bench.run(fn, parameters={"a": [2]}, n_iterations=2)

    assert first.executed == 2
    assert first.skipped == 0
    assert second.executed == 0
    assert second.skipped == 2

    with sqlite3.connect(cache_file) as connection:
        rows = connection.execute("SELECT COUNT(*) FROM benchmark_runs").fetchone()

    assert rows is not None
    assert rows[0] == 2


def test_dataframe_exports_cached_rows(tmp_path) -> None:
    cache_file = tmp_path / "cache.db"

    def fn(a):
        return a + 10

    bench = Benchmark(cache_file)
    bench.run(fn, parameters={"a": [1, 2]}, n_iterations=1)

    frame = bench.dataframe()

    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 2
    assert "function_name" in frame.columns
    assert "param_a" in frame.columns
    assert "result" in frame.columns
    assert "success" in frame.columns
    assert frame["success"].dtype == bool
