from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from numbers import Number
from pathlib import Path
from time import perf_counter
from typing import Any, Callable
import json
import sqlite3
import sys

import pandas as pd
from tqdm.auto import tqdm


@dataclass(frozen=True)
class BenchmarkRunSummary:
    executed: int
    skipped: int
    total_requested: int
    cache_file: Path


class Benchmark:
    """SQLite-backed benchmark runner with resumable execution."""

    _TABLE_NAME = "benchmark_runs"

    def __init__(self, cache_file: str | Path) -> None:
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_database()

    def run(
        self,
        func: Callable[..., Any],
        parameters: dict[str, list[Any]],
        n_iterations: int,
        parallel: bool = False,
        max_workers: int | None = None,
    ) -> BenchmarkRunSummary:
        """
        Benchmark ``func`` for all combinations in ``parameters``.

        Completed executions are cached in SQLite and skipped on restart.
        """
        if n_iterations <= 0:
            raise ValueError("n_iterations must be > 0")
        if not parameters:
            raise ValueError("parameters must not be empty")

        function_name = getattr(func, "__name__", func.__class__.__name__)
        combos = list(self._parameter_combinations(parameters))
        seen = self._load_seen_keys()

        tasks: list[tuple[dict[str, Any], int, str]] = []
        for combo in combos:
            params_json = self._to_stable_json(combo)
            for iteration in range(n_iterations):
                key = self._make_key(function_name, params_json, iteration)
                if key in seen:
                    continue
                tasks.append((combo, iteration, params_json))

        total_requested = len(combos) * n_iterations
        skipped = total_requested - len(tasks)

        if not tasks:
            return BenchmarkRunSummary(
                executed=0,
                skipped=skipped,
                total_requested=total_requested,
                cache_file=self.cache_file,
            )

        executed = 0
        if parallel:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_map = {
                    executor.submit(self._execute_once, func, combo, iteration, params_json, function_name): (
                        combo,
                        iteration,
                        params_json,
                    )
                    for combo, iteration, params_json in tasks
                }

                for future in tqdm(as_completed(future_map), total=len(future_map), desc="Benchmarking", unit="run"):
                    record = future.result()
                    self._append_record(record)
                    seen.add(self._make_key(function_name, record["params_json"], record["iteration"]))
                    executed += 1
        else:
            for combo, iteration, params_json in tqdm(tasks, total=len(tasks), desc="Benchmarking", unit="run"):
                record = self._execute_once(func, combo, iteration, params_json, function_name)
                self._append_record(record)
                seen.add(self._make_key(function_name, params_json, iteration))
                executed += 1

        return BenchmarkRunSummary(
            executed=executed,
            skipped=skipped,
            total_requested=total_requested,
            cache_file=self.cache_file,
        )

    def dataframe(self) -> pd.DataFrame:
        """Return cached benchmark runs as a pandas DataFrame."""
        with sqlite3.connect(self.cache_file) as connection:
            frame = pd.read_sql_query(
                f"SELECT * FROM {self._quote_identifier(self._TABLE_NAME)}",
                connection,
            )

        if "success" in frame.columns:
            frame["success"] = frame["success"].astype(bool)

        return frame

    def _execute_once(
        self,
        func: Callable[..., Any],
        combo: dict[str, Any],
        iteration: int,
        params_json: str,
        function_name: str,
    ) -> dict[str, Any]:
        started_at = datetime.now(timezone.utc)
        t0 = perf_counter()
        try:
            result = func(**combo)
            duration = perf_counter() - t0
            return {
                "function_name": function_name,
                "params_json": params_json,
                **self._parameter_columns(combo),
                "result_json": self._safe_json_or_none(result),
                "result": repr(result),
                "duration_seconds": duration,
                "iteration": iteration,
                "started_at_utc": started_at.isoformat(),
                "success": True,
                "error_type": None,
                "error_message": None,
            }
        except Exception as exc:
            duration = perf_counter() - t0
            return {
                "function_name": function_name,
                "params_json": params_json,
                **self._parameter_columns(combo),
                "result_json": None,
                "result": None,
                "duration_seconds": duration,
                "iteration": iteration,
                "started_at_utc": started_at.isoformat(),
                "success": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }

    def _append_record(self, record: dict[str, Any]) -> None:
        param_columns = [column for column in record if column.startswith("param_")]
        self._ensure_parameter_columns(param_columns)

        columns = list(record.keys())
        placeholders = ", ".join("?" for _ in columns)
        quoted_columns = ", ".join(self._quote_identifier(column) for column in columns)
        sql = f"INSERT INTO {self._quote_identifier(self._TABLE_NAME)} ({quoted_columns}) VALUES ({placeholders})"
        values = [self._sqlite_value(record[column]) for column in columns]

        self._execute_sql_with_retry(sql, values)

    def _load_seen_keys(self) -> set[tuple[str, str, int]]:
        if not self.cache_file.exists():
            return set()
        try:
            with sqlite3.connect(self.cache_file) as connection:
                rows = connection.execute(
                    f"SELECT function_name, params_json, iteration FROM {self._quote_identifier(self._TABLE_NAME)}"
                ).fetchall()
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"Invalid SQLite cache file: {self.cache_file}") from exc

        return {
            self._make_key(str(function_name), str(params_json), int(iteration))
            for function_name, params_json, iteration in rows
        }

    def _ensure_database(self) -> None:
        create_table_sql = f"""
            CREATE TABLE IF NOT EXISTS {self._quote_identifier(self._TABLE_NAME)} (
                function_name TEXT NOT NULL,
                params_json TEXT NOT NULL,
                result_json TEXT,
                result TEXT,
                duration_seconds REAL NOT NULL,
                iteration INTEGER NOT NULL,
                started_at_utc TEXT NOT NULL,
                success INTEGER NOT NULL,
                error_type TEXT,
                error_message TEXT
            )
        """
        create_index_sql = f"""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_benchmark_runs_unique
            ON {self._quote_identifier(self._TABLE_NAME)} (function_name, params_json, iteration)
        """

        try:
            with sqlite3.connect(self.cache_file) as connection:
                connection.execute(create_table_sql)
                connection.execute(create_index_sql)
                connection.commit()
        except sqlite3.DatabaseError as exc:
            raise ValueError(
                f"Cache file is not a valid SQLite database: {self.cache_file}. "
                "Use a new file path (for example, cache.db) or remove the old cache file."
            ) from exc

    def _ensure_parameter_columns(self, columns: list[str]) -> None:
        if not columns:
            return

        try:
            with sqlite3.connect(self.cache_file) as connection:
                existing_columns = {
                    str(row[1])
                    for row in connection.execute(
                        f"PRAGMA table_info({self._quote_identifier(self._TABLE_NAME)})"
                    ).fetchall()
                }

                for column in columns:
                    if column in existing_columns:
                        continue
                    connection.execute(
                        f"ALTER TABLE {self._quote_identifier(self._TABLE_NAME)} "
                        f"ADD COLUMN {self._quote_identifier(column)} NUMERIC"
                    )
                connection.commit()
        except sqlite3.DatabaseError as exc:
            print(
                f"Warning: cache schema update failed for {self.cache_file}: {exc}. Retrying once.",
                file=sys.stderr,
            )
            with sqlite3.connect(self.cache_file) as connection:
                existing_columns = {
                    str(row[1])
                    for row in connection.execute(
                        f"PRAGMA table_info({self._quote_identifier(self._TABLE_NAME)})"
                    ).fetchall()
                }
                for column in columns:
                    if column in existing_columns:
                        continue
                    connection.execute(
                        f"ALTER TABLE {self._quote_identifier(self._TABLE_NAME)} "
                        f"ADD COLUMN {self._quote_identifier(column)} NUMERIC"
                    )
                connection.commit()

    def _execute_sql_with_retry(self, sql: str, values: list[Any]) -> None:
        try:
            with sqlite3.connect(self.cache_file) as connection:
                connection.execute(sql, values)
                connection.commit()
        except sqlite3.DatabaseError as exc:
            print(
                f"Warning: cache write failed for {self.cache_file}: {exc}. Retrying write once.",
                file=sys.stderr,
            )
            with sqlite3.connect(self.cache_file) as connection:
                connection.execute(sql, values)
                connection.commit()

    @staticmethod
    def _parameter_combinations(parameters: dict[str, list[Any]]) -> list[dict[str, Any]]:
        names = list(parameters.keys())
        values = [parameters[name] for name in names]
        if any(len(v) == 0 for v in values):
            raise ValueError("All parameter value lists must be non-empty")
        return [dict(zip(names, combo)) for combo in product(*values)]

    @staticmethod
    def _to_stable_json(value: Any) -> str:
        try:
            return json.dumps(value, sort_keys=True, default=Benchmark._json_fallback)
        except TypeError:
            return repr(value)

    @staticmethod
    def _safe_json_or_none(value: Any) -> str | None:
        try:
            return json.dumps(value, sort_keys=True, default=Benchmark._json_fallback)
        except TypeError:
            return None

    @staticmethod
    def _parameter_columns(combo: dict[str, Any]) -> dict[str, Any]:
        param_columns: dict[str, Any] = {}
        for name, value in combo.items():
            param_columns[f"param_{name}"] = value if isinstance(value, (str, Number)) else None
        return param_columns

    @staticmethod
    def _json_fallback(obj: Any) -> str:
        return repr(obj)

    @staticmethod
    def _quote_identifier(identifier: str) -> str:
        escaped = identifier.replace('"', '""')
        return f'"{escaped}"'

    @staticmethod
    def _sqlite_value(value: Any) -> Any:
        if isinstance(value, bool):
            return int(value)
        return value

    @staticmethod
    def _make_key(function_name: str, params_json: str, iteration: int) -> tuple[str, str, int]:
        return function_name, params_json, iteration
