"""Backend-free CSV record framing and typed scalar rendering."""

import csv
import math
from datetime import date, datetime, time


def read_rows(path, columns, options):
    if not path.is_file():
        raise ValueError("regular_file_required")
    with path.open(encoding=options.encoding, newline="") as stream:
        reader = csv.reader(stream, delimiter=options.delimiter, strict=True)
        header = next(reader, [])
        if not header or len(header) != len(set(header)) or set(header) != set(columns):
            raise ValueError("matching_unique_header_required")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError("matching_row_width_required")
            rows.append([None if value in options.null_values else value for value in row])
    return header, rows


def render_value(value, column, options):
    if value is None:
        if not column.nullable:
            raise ValueError("nonnull_column_required")
        return options.null_value
    dtype = column.dtype
    if dtype == "string":
        if type(value) is not str:
            raise ValueError("string_value_required")
        rendered = value
    elif dtype == "boolean":
        if type(value) is not bool:
            raise ValueError("boolean_value_required")
        rendered = "true" if value else "false"
    elif dtype == "int64":
        if type(value) is not int or not -(2**63) <= value <= 2**63 - 1:
            raise ValueError("int64_value_required")
        rendered = str(value)
    elif dtype == "float64":
        if type(value) not in {int, float} or not math.isfinite(value):
            raise ValueError("finite_float_required")
        rendered = str(float(value)).replace(".", options.decimal)
    else:
        if not isinstance(value, date) or (
            dtype == "timestamp" and not isinstance(value, datetime)
        ):
            raise ValueError("matching_temporal_type_required")
        if (
            dtype == "date"
            and isinstance(value, datetime)
            and value.time().replace(tzinfo=None) != time()
        ):
            raise ValueError("midnight_date_required")
        rendered = value.strftime(options.date_formats[column.name])
    if rendered == options.null_value:
        raise ValueError("null_token_collision")
    return rendered
