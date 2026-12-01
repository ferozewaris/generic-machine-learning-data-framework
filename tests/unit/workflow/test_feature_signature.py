import pandas as pd
import pytest

from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, ColumnSpec, DatasetRef, FitData
from gmldf.model_lifecycle.predictor import Predictor


@pytest.fixture
def feature_input():
    signature = (ColumnSpec(name="date", dtype="timestamp", nullable=False),)
    predictor = Predictor(
        model=ArtifactRef(
            uri="file:///approved/model.zip",
            version="v1",
            kind="model",
            checksum="sha256:" + "a" * 64,
            producing_run_id="training",
        ),
        feature_signature=signature,
        fit=FitData(dataset_ids=["train"], row_count=10),
        _native=object(),
    )
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=2, tz="UTC")})
    dataset = DatasetRef(
        id="future",
        engine="pandas",
        columns=[signature[0].model_copy(update={"nullable": True})],
        materialization="memory",
        row_count=2,
        source_uri="file:///future.parquet",
        source_version="v1",
    ).with_handle(frame)
    return predictor, dataset


def test_verified_batch_features_refine_nullable_schema_without_fitting_or_mutating(feature_input):
    predictor, dataset = feature_input
    before = dataset.handle.copy(deep=True)
    refined = predictor.validate_features(dataset)
    assert tuple(refined.columns) == predictor.feature_signature
    assert refined.handle is dataset.handle
    assert dataset.columns[0].nullable is True
    assert refined.id == dataset.id
    assert refined.source_uri == dataset.source_uri
    assert refined.source_version == dataset.source_version
    assert refined.row_count == dataset.row_count
    pd.testing.assert_frame_equal(dataset.handle, before)


@pytest.mark.parametrize(
    "invalid", ["null", "missing", "extra", "dtype", "row_count", "engine", "unbound"]
)
def test_feature_refinement_rejects_invalid_batch_without_relabeling_it(feature_input, invalid):
    predictor, dataset = feature_input
    frame = dataset.handle.copy(deep=True)
    if invalid == "null":
        frame.loc[0, "date"] = pd.NaT
    elif invalid == "missing":
        frame = frame.rename(columns={"date": "other"})
    elif invalid == "extra":
        frame["extra"] = 1
    elif invalid == "dtype":
        dataset = dataset.model_copy(
            update={"columns": [dataset.columns[0].model_copy(update={"dtype": "string"})]}
        )
    elif invalid == "row_count":
        dataset = dataset.model_copy(update={"row_count": 3})
    elif invalid == "engine":
        dataset = dataset.model_copy(update={"engine": "spark"})
    dataset = dataset.with_handle(None if invalid == "unbound" else frame)
    with pytest.raises(FrameworkError) as caught:
        predictor.validate_features(dataset)
    assert caught.value.error.code in {"DATA_INVALID", "CAPABILITY_UNSUPPORTED"}
    assert dataset.columns[0].nullable is True
