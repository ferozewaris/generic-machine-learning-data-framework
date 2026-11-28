"""Native batch-frame schema checks for Spark I/O; never collect business rows."""

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec

PHYSICAL_TYPES = {
    "int64": "bigint",
    "float64": "double",
    "string": "string",
    "boolean": "boolean",
    "date": "date",
    "timestamp": "timestamp",
}


def native_columns(frame, declared, *, path):
    from pyspark.sql import DataFrame

    if (
        not isinstance(frame, DataFrame)
        or frame.isStreaming
        or [field.name for field in frame.schema.fields] != list(declared)
        or any(dtype not in PHYSICAL_TYPES for dtype in declared.values())
        or any(
            field.dataType.simpleString() != PHYSICAL_TYPES[declared[field.name]]
            for field in frame.schema.fields
        )
    ):
        raise FrameworkError("DATA_INVALID", path=path)
    return [
        ColumnSpec(name=field.name, dtype=declared[field.name], nullable=field.nullable)
        for field in frame.schema.fields
    ]
