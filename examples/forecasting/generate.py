"""Generate deterministic, non-sensitive recipe inputs without replacing files."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "generated")
    parser.add_argument("--parquet", action="store_true")
    args = parser.parse_args()
    if args.parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = datetime(2023, 1, 1, tzinfo=timezone.utc)
    batches = {
        "input": (
            [start + timedelta(days=i) for i in range(731)],
            [(500 + i + 50 * (i % 7)) / 5 for i in range(731)],
        ),
        "future-evaluated": (
            [datetime(2024, 12, 4, tzinfo=timezone.utc) + timedelta(days=i) for i in range(28)],
            None,
        ),
        "future-refit": (
            [datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i) for i in range(28)],
            None,
        ),
    }
    for name, (dates, values) in batches.items():
        with (args.output_dir / f"{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["date"] if values is None else ["date", "value"])
            for i, date in enumerate(dates):
                row = [date.strftime("%Y-%m-%d")]
                if values is not None:
                    row.append(f"{values[i]:.1f}")
                writer.writerow(row)
        if args.parquet:
            columns = {"date": pa.array(dates, type=pa.timestamp("ns", tz="UTC"))}
            if values is not None:
                columns["value"] = pa.array(values, type=pa.float64())
            with (args.output_dir / f"{name}.parquet").open("xb") as stream:
                pq.write_table(pa.table(columns), stream)


if __name__ == "__main__":
    main()
