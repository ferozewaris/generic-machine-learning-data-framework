"""Bound values, strict table identifiers and provider-owned transaction semantics."""

import hashlib
import json
import math
import re
from datetime import date, datetime
from decimal import Decimal
from itertools import islice
from typing import Annotated, Literal, Protocol

from pydantic import Field, model_validator

from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.secrets import public_error
from gmldf.core.types import Checksum, Manifest, Text, WriteReceipt
from gmldf.data_io.base import WriteFailure


class DecimalType(Spec):
    precision: Annotated[int, Field(ge=1, le=38)]
    scale: Annotated[int, Field(ge=0, le=38)]

    @model_validator(mode="after")
    def valid_scale(self):
        if self.scale > self.precision:
            raise ValueError("scale_exceeds_precision")
        return self


class WriteIdentity(Spec):
    key: Text
    payload_checksum: Checksum
    config_digest: Checksum


def quote_identifier(identifier, driver):
    quotes = {
        "sqlserver": ("[", "]", 128),
        "oracle": ('"', '"', 128),
        "snowflake": ('"', '"', 255),
        "databricks": ("`", "`", 255),
    }
    if driver not in quotes:
        raise ConfigError("sql.driver", "supported_driver_required")
    left, right, limit = quotes[driver]
    parts = identifier.split(".") if isinstance(identifier, str) else []
    if not 1 <= len(parts) <= 3 or any(
        len(part.encode("utf-8")) > limit or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) is None
        for part in parts
    ):
        raise ConfigError("sql.identifier", "explicit_identifier_segments_required")
    return ".".join(left + part + right for part in parts)


def select_equal(table, columns, filters, driver):
    if not columns or isinstance(columns, str):
        raise ConfigError("sql.columns", "explicit_columns_required")
    projected = ", ".join(quote_identifier(column, driver) for column in columns)
    statement = f"SELECT {projected} FROM {quote_identifier(table, driver)}"
    predicates, values = [], []
    for column, value in filters.items():
        name = quote_identifier(column, driver)
        if value is None:
            predicates.append(f"{name} IS NULL")
            continue
        if not isinstance(value, (str, int, float, Decimal, date, datetime, bytes)) or (
            isinstance(value, float)
            and not math.isfinite(value)
            or isinstance(value, Decimal)
            and not value.is_finite()
        ):
            raise ConfigError("sql.parameters", "finite_scalar_values_required")
        values.append(value)
        marker = (
            f":{len(values)}" if driver == "oracle" else ("%s" if driver == "snowflake" else "?")
        )
        predicates.append(f"{name} = {marker}")
    if predicates:
        statement += " WHERE " + " AND ".join(predicates)
    return statement, tuple(values)


class WriteTransaction(Protocol):
    """All methods share one DB transaction; claim serializes concurrent unique keys.

    claim returns a committed row count or reserves a new key and returns None.
    It rejects a changed fingerprint, pending/incomplete evidence, or unavailable
    ledger. No adapter may implement this ledger as an in-memory retry cache.
    """

    def begin(self) -> None: ...
    def claim(self, key: str, fingerprint: str) -> int | None: ...
    def finish(self, key: str, row_count: int) -> None: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...


def publish_transaction(transaction: WriteTransaction, sink, destination, identity, write):
    identity = WriteIdentity.model_validate(identity)
    receipt = WriteReceipt(
        output_id=sink.id,
        destination=destination,
        mode=sink.mode,
        commit_status="not_committed",
        retry_safety="never",
    )
    fingerprint = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                {
                    **identity.model_dump(),
                    "destination": destination,
                    "mode": sink.mode,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
    )
    begun, committing = False, False
    try:
        transaction.begin()
        begun = True
        count = transaction.claim(identity.key, fingerprint)
        if count is not None:
            if type(count) is not int or count < 0:
                raise ConfigError("sql.ledger", "committed_row_count_required")
            receipt = receipt.model_copy(
                update={"commit_status": "committed", "row_count": count, "commit_id": fingerprint}
            )
            transaction.rollback()
            begun = False
            return receipt
        count = write(transaction)
        if type(count) is not int or count < 0:
            raise ConfigError("sql.row_count", "nonnegative_row_count_required")
        transaction.finish(identity.key, count)
        committing = True
        transaction.commit()
        begun = False
        return receipt.model_copy(
            update={"commit_status": "committed", "row_count": count, "commit_id": fingerprint}
        )
    except Exception as cause:
        status = receipt.commit_status
        if committing:
            status = "unknown"
        if begun:
            try:
                transaction.rollback()
            except Exception:
                if status != "committed":
                    status = "unknown"
        failure = WriteFailure(receipt.model_copy(update={"commit_status": status}))
        error = public_error(cause)
        FrameworkError.__init__(
            failure, error.code, path=f"outputs.{sink.id}", retry_safety=receipt.retry_safety
        )
        raise failure from cause


class ReadBounds(Spec):
    max_rows: Annotated[int, Field(ge=1)]
    max_bytes: Annotated[int, Field(ge=1)]
    batch_rows: Annotated[int, Field(ge=1, le=10000)] = 1000
    consistency: Literal["repeatable", "limited"]


class SQLSnapshot(Manifest):
    consistency: Literal["repeatable", "limited"]
    version: Text | None = None
    row_count: Annotated[int, Field(ge=0)]
    logical_bytes: Annotated[int, Field(ge=0)]


def _value_bytes(value):
    if value is None:
        return 1
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, (datetime, date)):
        return len(value.isoformat().encode())
    if isinstance(value, (str, int, float, Decimal)):
        if (
            isinstance(value, float)
            and not math.isfinite(value)
            or isinstance(value, Decimal)
            and not value.is_finite()
        ):
            raise FrameworkError("DATA_INVALID", path="sql.values")
        return len(str(value).encode("utf-8"))
    raise FrameworkError("DATA_INVALID", path="sql.values")


def fetch_bounded(cursor, bounds: ReadBounds, *, version=None, context=None):
    bounds = ReadBounds.model_validate(bounds)
    if bounds.consistency == "repeatable" and (not isinstance(version, str) or not version):
        raise ConfigError("sql.snapshot", "repeatable_snapshot_evidence_required")
    rows, size = [], 0
    while True:
        if context is not None:
            from gmldf.data_io.object_store import check_context

            check_context(context)
        batch = cursor.fetchmany(min(bounds.batch_rows, bounds.max_rows - len(rows) + 1))
        if not batch:
            break
        for row in batch:
            size += 8 + sum(8 + _value_bytes(value) for value in row)
            if len(rows) >= bounds.max_rows or size > bounds.max_bytes:
                raise FrameworkError("RESOURCE_LIMIT", path="sql.materialization")
            rows.append(tuple(row))
    return rows, SQLSnapshot(
        consistency=bounds.consistency, version=version, row_count=len(rows), logical_bytes=size
    )


def native_frame(rows, columns):
    import pandas as pd

    values = {}
    checks = {
        "string": lambda v: isinstance(v, str),
        "int64": lambda v: type(v) is int and -(2**63) <= v < 2**63,
        "float64": lambda v: type(v) is float and math.isfinite(v),
        "boolean": lambda v: type(v) is bool,
        "decimal": lambda v: isinstance(v, Decimal) and v.is_finite(),
        "date": lambda v: type(v) is date,
        "timestamp": lambda v: isinstance(v, datetime) and v.tzinfo is None,
    }
    pandas_types = {
        "string": pd.StringDtype(storage="python"),
        "int64": "Int64",
        "float64": "Float64",
        "boolean": "boolean",
        "decimal": "object",
        "date": "object",
        "timestamp": "datetime64[us]",
    }
    if any(dtype not in checks for dtype in columns.values()):
        raise FrameworkError("DATA_INVALID", path="sql.columns")
    if any(len(row) != len(columns) for row in rows):
        raise FrameworkError("DATA_INVALID", path="sql.columns")
    for index, (name, dtype) in enumerate(columns.items()):
        cells = [row[index] for row in rows]
        if any(value is not None and not checks[dtype](value) for value in cells):
            raise FrameworkError("DATA_INVALID", path="sql.columns")
        values[name] = pd.Series(cells, dtype=pandas_types[dtype])
    return pd.DataFrame(values)


class _FrameRows:
    def __init__(self, frame):
        import pandas as pd

        self._string_columns = {
            index for index, dtype in enumerate(frame.dtypes) if isinstance(dtype, pd.StringDtype)
        }
        self._rows = frame.itertuples(index=False, name=None)

    def fetchmany(self, count):
        import numpy as np
        import pandas as pd

        def cell(index, value):
            if index in self._string_columns and pd.isna(value):
                return None
            if value is None or value is pd.NA or value is pd.NaT:
                return None
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, pd.Timestamp):
                if value.nanosecond:
                    raise FrameworkError("DATA_INVALID", path="sql.timestamp_precision")
                return value.to_pydatetime()
            return value

        return [
            tuple(cell(index, value) for index, value in enumerate(row))
            for row in islice(self._rows, count)
        ]


def prepare_rows(dataset, bounds, context):
    import pandas as pd

    if dataset.engine != "pandas" or not isinstance(dataset.handle, pd.DataFrame):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    columns = {column.name: column.dtype for column in dataset.columns}
    if (
        not columns
        or list(columns) != list(dataset.handle.columns)
        or any("." in name for name in columns)
    ):
        raise FrameworkError("DATA_INVALID", path="dataset.columns")
    if dataset.row_count is not None and dataset.row_count != len(dataset.handle):
        raise FrameworkError("DATA_INVALID", path="dataset.row_count")
    if len(dataset.handle) > bounds.max_rows:
        raise FrameworkError("RESOURCE_LIMIT", path="sql.materialization")
    rows, _ = fetch_bounded(
        _FrameRows(dataset.handle),
        ReadBounds(max_rows=bounds.max_rows, max_bytes=bounds.max_bytes, consistency="limited"),
        context=context,
    )
    native_frame(rows, columns)
    return rows, columns


def table_payload_checksum(dataset, rows):
    digest = hashlib.sha256()
    digest.update(
        json.dumps([column.model_dump() for column in dataset.columns], sort_keys=True).encode()
    )
    for row in rows:
        digest.update(
            b"\n"
            + json.dumps(
                row, default=str, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).encode()
        )
    return "sha256:" + digest.hexdigest()
