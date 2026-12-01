import io
import json
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest

from gmldf.model_lifecycle.spark_pipeline import _extract


def files():
    state = {
        "task": "regression",
        "algorithm": "pyspark.linear_regression",
        "parameters": {},
        "features": {"features": ["x"], "numeric": ["x"]},
        "input_signature": [{"name": "x", "dtype": "float64"}],
        "classes": [],
        "fit_rows": 10,
        "seed": 42,
    }
    metadata = {
        "class": "org.apache.spark.ml.PipelineModel",
        "uid": "Pipeline_abc",
        "sparkVersion": "4.3.0",
        "paramMap": {"stageUids": ["LinearRegression_abc"]},
    }
    return {
        "gmldf-model.json": json.dumps(state).encode(),
        "pipeline/metadata/part-00000": json.dumps(metadata).encode(),
    }


def archive(entries, compression=ZIP_STORED):
    stream = io.BytesIO()
    with ZipFile(stream, "w", compression=compression) as output:
        for name, data in entries.items():
            output.writestr(name, data)
    return stream.getvalue()


def test_native_archive_parser_accepts_only_bounded_owned_files(tmp_path):
    state = _extract(archive(files()), tmp_path)
    assert state.algorithm == "pyspark.linear_regression" and state.fit_rows == 10
    assert (tmp_path / "pipeline/metadata/part-00000").is_file()


@pytest.mark.parametrize(
    "change",
    [
        "parent",
        "absolute",
        "compressed",
        "class",
        "uid",
        "python",
        "version",
        "duplicate_json",
        "metadata_name",
    ],
)
def test_native_archive_parser_rejects_unsafe_paths_and_unapproved_native_metadata(
    tmp_path, change
):
    entries = files()
    metadata = json.loads(entries["pipeline/metadata/part-00000"])
    compression = ZIP_STORED
    if change == "parent":
        entries["../outside"] = b"forbidden"
    elif change == "absolute":
        entries["/outside"] = b"forbidden"
    elif change == "compressed":
        compression = ZIP_DEFLATED
    elif change == "class":
        metadata["class"] = "org.apache.spark.ml.feature.SQLTransformer"
    elif change == "uid":
        metadata["paramMap"]["stageUids"] = ["../../outside"]
    elif change == "python":
        metadata["paramMap"]["language"] = "Python"
    elif change == "version":
        metadata["sparkVersion"] = "3.5.0"
    entries["pipeline/metadata/part-00000"] = json.dumps(metadata).encode()
    if change == "metadata_name":
        entries["pipeline/metadata/other.json"] = entries.pop("pipeline/metadata/part-00000")
    if change == "duplicate_json":
        entries["pipeline/metadata/part-00000"] = (
            b'{"class":"org.apache.spark.ml.PipelineModel","class":"bad"}'
        )
    with pytest.raises(ValueError):
        _extract(archive(entries, compression), tmp_path)
    assert not (tmp_path.parent / "outside").exists()
