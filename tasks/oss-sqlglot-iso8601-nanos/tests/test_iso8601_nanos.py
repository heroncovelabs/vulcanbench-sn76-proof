import pytest

import sqlglot
from sqlglot import exp

SQL = "SELECT FROM_ISO8601_TIMESTAMP_NANOS('2020-01-01T00:00:00.123456789Z')"
ARG = "'2020-01-01T00:00:00.123456789Z'"


@pytest.mark.parametrize(
    "dialect,type_",
    [
        ("snowflake", "TIMESTAMPTZ"),
        ("spark", "TIMESTAMP"),
        ("databricks", "TIMESTAMP"),
        ("bigquery", "TIMESTAMP"),
        ("duckdb", "TIMESTAMPTZ"),
    ],
)
def test_presto_to_other(dialect, type_):
    assert sqlglot.transpile(SQL, read="presto", write=dialect) == [
        f"SELECT CAST({ARG} AS {type_})"
    ]


@pytest.mark.parametrize("dialect", ["presto", "trino", "athena"])
def test_presto_family_roundtrip(dialect):
    assert sqlglot.transpile(SQL, read="presto", write=dialect) == [SQL]
    assert sqlglot.transpile(SQL, read=dialect, write=dialect) == [SQL]


def test_parses_to_dedicated_node():
    node = sqlglot.parse_one(SQL, read="presto").selects[0]
    assert isinstance(node, exp.FromISO8601TimestampNanos)
    assert node.this.name == "2020-01-01T00:00:00.123456789Z"


def test_column_argument():
    assert sqlglot.transpile(
        "SELECT FROM_ISO8601_TIMESTAMP_NANOS(c) FROM t", read="presto", write="duckdb"
    ) == ["SELECT CAST(c AS TIMESTAMPTZ) FROM t"]


def test_non_nanos_unchanged():
    assert sqlglot.transpile(
        "SELECT FROM_ISO8601_TIMESTAMP('2020-01-01T00:00:00Z')", read="presto", write="presto"
    ) == ["SELECT FROM_ISO8601_TIMESTAMP('2020-01-01T00:00:00Z')"]
