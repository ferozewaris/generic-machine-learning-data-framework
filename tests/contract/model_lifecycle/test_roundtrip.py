import math
import platform
from importlib.metadata import version

import pandas as pd
import pytest

from gmldf.automl.candidates.arima import ArimaParams, fit_arima
from gmldf.automl.candidates.naive import fit_naive
from gmldf.automl.candidates.persistence import serialize_pipeline
from gmldf.automl.candidates.profiles import ARIMA, NAIVE_LAST
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, CandidateRecord, RunContext, RunIdentity, TrainingResult
from gmldf.model_lifecycle.local import save


@pytest.fixture
def native_bundle(tmp_path, request):
    algorithm = getattr(request, "param", "naive.last")
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC"),
            "value": [10.0 + index * 0.2 + math.sin(index) for index in range(40)],
        }
    )
    parameters = (
        ArimaParams(order=[1, 0, 0], trend="c").model_dump(mode="json")
        if algorithm == "statsmodels.arima"
        else {}
    )
    profile = ARIMA if parameters else NAIVE_LAST
    options = dict(time_column="date", target="value", frequency="D")
    native = (
        fit_arima(frame.iloc[:32], parameters=parameters, **options)
        if parameters
        else fit_naive(frame.iloc[:32], **options)
    )
    selected = CandidateRecord(
        trial_id="trial_0",
        algorithm=algorithm,
        parameters=parameters,
        status="succeeded",
        validation_score=1.5,
        fit_count=1,
    )
    payload = serialize_pipeline(native, selected, profile.dependencies)
    model = ArtifactRef(
        uri="memory://run/evaluated",
        version="evaluated",
        kind="model",
        checksum=payload.checksum,
        producing_run_id="run",
    )
    result = TrainingResult(
        model=model,
        evaluated_model=model,
        assessment=dict(
            model=model, metric="mae", greater_is_better=False, validation_score=1.5, test_score=2.5
        ),
        candidates=[selected],
        resolved_search=[dict(algorithm=algorithm, defaults_version=algorithm + ".v1", domain={})],
        feature_signature=[dict(name="date", dtype="timestamp", nullable=False)],
        evaluated_fit=dict(dataset_ids=["raw"], row_count=32, cutoff=native.cutoff),
        predictions=dict(
            id="test_predictions",
            engine="pandas",
            materialization="memory",
            row_count=8,
            columns=[
                dict(name="timestamp", dtype="timestamp", nullable=False),
                dict(name="prediction", dtype="float64", nullable=False),
            ],
        ),
        pipeline=payload,
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": platform.python_version()},
        ),
        artifact_root=tmp_path.as_uri(),
        allowed_capabilities=[
            "local_model_bundle_save",
            "local_model_bundle_load",
            "local_pickle_load",
        ],
        trusted_artifact_roots=[tmp_path.as_uri()],
    )
    return result, context, native, frame


@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_native_pipeline_reload_preserves_forecast_and_identity(native_bundle):
    from gmldf.model_lifecycle.serializers import load_native

    result, context, native, _ = native_bundle
    reference = save(result, context)
    restored, metadata = load_native(reference, context)
    pd.testing.assert_frame_equal(restored.forecast(8), native.forecast(8), rtol=1e-12, atol=1e-12)
    assert restored.cutoff == metadata.evaluated_fit.cutoff == native.cutoff
    assert metadata.feature_signature == result.feature_signature
    assert metadata.model == metadata.assessment.model == metadata.evaluated_model == reference
    assert metadata.refit_model is None
    assert metadata.predictions.handle is None
    assert metadata.pipeline.content == result.pipeline.content
    profile = ARIMA if hasattr(native, "parameters") else NAIVE_LAST
    assert metadata.pipeline.dependencies == {
        **profile.dependencies,
        **{name: version(name) for name in ("gmldf", "pydantic", "pydantic-core")},
        "python": platform.python_version(),
    }


@pytest.mark.parametrize(
    "change",
    [
        "format",
        "task",
        "preprocessing",
        "signature",
        "output_signature",
        "cutoff",
        "zero_fit",
        "missing_dependencies",
        "python",
        "backend_version",
        "framework_version",
        "algorithm",
    ],
)
@pytest.mark.parametrize("native_bundle", ["statsmodels.arima"], indirect=True)
def test_invalid_native_metadata_fails_before_pickle(native_bundle, monkeypatch, change):
    import pickle

    from gmldf.model_lifecycle.serializers import load_native

    result, context, _, _ = native_bundle
    if change in {"format", "task", "preprocessing"}:
        update = {
            "format": "unknown.v1",
            "task": "regression",
            "preprocessing": ["missing-transform"],
        }
        result = result.model_copy(
            update={"pipeline": result.pipeline.model_copy(update={change: update[change]})}
        )
    elif change in {"signature", "output_signature"}:
        if change == "signature":
            result = result.model_copy(update={"feature_signature": []})
        else:
            result = result.model_copy(
                update={"predictions": result.predictions.model_copy(update={"columns": []})}
            )
    elif change in {"cutoff", "zero_fit"}:
        result = result.model_copy(
            update={
                "evaluated_fit": result.evaluated_fit.model_copy(
                    update={"cutoff": None} if change == "cutoff" else {"row_count": 0}
                )
            }
        )
    elif change == "algorithm":
        result = result.model_copy(
            update={
                "candidates": [result.candidates[0].model_copy(update={"algorithm": "unlisted"})]
            }
        )
    else:
        dependencies = dict(result.pipeline.dependencies)
        key = {
            "missing_dependencies": "numpy",
            "python": "python",
            "backend_version": "statsmodels",
            "framework_version": "gmldf",
        }[change]
        if change == "missing_dependencies":
            del dependencies[key]
        else:
            dependencies[key] = "incompatible"
        result = result.model_copy(
            update={"pipeline": result.pipeline.model_copy(update={"dependencies": dependencies})}
        )
    reference = save(result, context)
    monkeypatch.setattr(
        pickle,
        "loads",
        lambda *args, **kwargs: pytest.fail("native execution before metadata approval"),
    )
    with pytest.raises(FrameworkError) as caught:
        load_native(reference, context)
    assert caught.value.error.code in {"DATA_INVALID", "CAPABILITY_UNSUPPORTED"}


@pytest.mark.parametrize("native_bundle", ["statsmodels.arima"], indirect=True)
def test_checksum_and_root_approval_do_not_enable_pickle(native_bundle, monkeypatch):
    import pickle

    from gmldf.model_lifecycle.serializers import load_native

    result, context, _, _ = native_bundle
    reference = save(result, context)
    context = context.model_copy(update={"allowed_capabilities": ["local_model_bundle_load"]})
    monkeypatch.setattr(pickle, "loads", lambda *args, **kwargs: pytest.fail("unapproved pickle"))
    with pytest.raises(FrameworkError) as caught:
        load_native(reference, context)
    assert caught.value.error.code == "POLICY_DENIED"


@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_load_does_not_fit_and_rejects_untrusted_or_corrupt_sources(native_bundle, monkeypatch):
    import pickle
    from pathlib import Path
    from urllib.parse import unquote, urlsplit

    from gmldf.automl.candidates import arima, naive
    from gmldf.model_lifecycle.serializers import load_native

    result, context, _, _ = native_bundle
    reference = save(result, context)

    def forbidden(*args, **kwargs):
        pytest.fail("loading must not fit or execute unapproved bytes")

    monkeypatch.setattr(arima, "fit_arima", forbidden)
    monkeypatch.setattr(naive, "fit_naive", forbidden)
    load_native(reference, context)
    monkeypatch.setattr(pickle, "loads", forbidden)
    denied = context.model_copy(update={"trusted_artifact_roots": []})
    with pytest.raises(FrameworkError) as caught:
        load_native(reference, denied)
    assert caught.value.error.code == "POLICY_DENIED"
    Path(unquote(urlsplit(reference.uri).path)).write_bytes(b"PRIVATE-CORRUPTED-PIPELINE")
    with pytest.raises(FrameworkError) as caught:
        load_native(reference, context)
    assert caught.value.error.code == "DATA_INVALID"
    assert "PRIVATE" not in str(caught.value)


@pytest.mark.parametrize(
    "change", ["fit_rows", "cutoff", "time_column", "parameters", "wrong_class", "corrupt"]
)
@pytest.mark.parametrize("native_bundle", ["statsmodels.arima"], indirect=True)
def test_deserialized_native_state_must_match_stored_identity(native_bundle, change):
    import pickle
    from datetime import timedelta

    from gmldf.model_lifecycle.bundles import checksum
    from gmldf.model_lifecycle.serializers import load_native

    result, context, _, _ = native_bundle
    if change in {"fit_rows", "cutoff"}:
        update = (
            {"row_count": 33}
            if change == "fit_rows"
            else {"cutoff": result.evaluated_fit.cutoff + timedelta(days=1)}
        )
        result = result.model_copy(
            update={"evaluated_fit": result.evaluated_fit.model_copy(update=update)}
        )
    elif change == "time_column":
        result = result.model_copy(
            update={
                "feature_signature": [
                    result.feature_signature[0].model_copy(update={"name": "other"})
                ]
            }
        )
    elif change == "parameters":
        parameters = {**result.candidates[0].parameters, "order": [0, 0, 0]}
        result = result.model_copy(
            update={
                "candidates": [result.candidates[0].model_copy(update={"parameters": parameters})]
            }
        )
    else:
        content = (
            pickle.dumps({"not": "a model"})
            if change == "wrong_class"
            else b"PRIVATE-MALFORMED-PIPELINE"
        )
        payload = result.pipeline.model_copy(update={"checksum": checksum(content)}).with_content(
            content
        )
        model = result.model.model_copy(update={"checksum": payload.checksum})
        result = result.model_copy(
            update={
                "pipeline": payload,
                "model": model,
                "evaluated_model": model,
                "assessment": result.assessment.model_copy(update={"model": model}),
            }
        )
    reference = save(result, context)
    with pytest.raises(FrameworkError) as caught:
        load_native(reference, context)
    assert caught.value.error.code == "DATA_INVALID"
    assert "PRIVATE" not in str(caught.value)


def with_native(result, native):
    profile = ARIMA if hasattr(native, "parameters") else NAIVE_LAST
    payload = serialize_pipeline(native, result.candidates[0], profile.dependencies)
    model = result.model.model_copy(update={"checksum": payload.checksum})
    return result.model_copy(
        update={
            "pipeline": payload,
            "model": model,
            "evaluated_model": model,
            "assessment": result.assessment.model_copy(update={"model": model}),
            "evaluated_fit": result.evaluated_fit.model_copy(update={"cutoff": native.cutoff}),
        }
    )


@pytest.mark.parametrize(
    "change", ["frequency", "optimizer_settings", "not_converged", "training_grid"]
)
@pytest.mark.parametrize("native_bundle", ["statsmodels.arima"], indirect=True)
def test_loaded_arima_origin_and_fit_settings_must_match_native_state(native_bundle, change):
    from gmldf.model_lifecycle.serializers import load_native

    result, context, native, _ = native_bundle
    if change == "frequency":
        native = native.model_copy(update={"frequency": "2D"})
    elif change == "optimizer_settings":
        parameters = native.parameters.model_copy(update={"maxiter": 80})
        native = native.model_copy(update={"parameters": parameters})
        record = result.candidates[0].model_copy(
            update={"parameters": parameters.model_dump(mode="json")}
        )
        result = result.model_copy(update={"candidates": [record]})
    elif change == "not_converged":
        native.results.mle_retvals["converged"] = False
    else:
        labels = native.results.model.data.row_labels.to_list()
        labels[1] = labels[0]
        native.results.model.data._cache["row_labels"] = pd.DatetimeIndex(labels)
        assert native.results.model.data.row_labels.has_duplicates
    result = with_native(result, native)
    reference = save(result, context)
    with pytest.raises(FrameworkError) as caught:
        load_native(reference, context)
    assert caught.value.error.code == "DATA_INVALID"


@pytest.mark.parametrize("frequency", ["24h", "2h"])
@pytest.mark.parametrize("native_bundle", ["statsmodels.arima"], indirect=True)
def test_equivalent_and_non_daily_native_grids_remain_supported(native_bundle, frequency):
    from gmldf.model_lifecycle.serializers import load_native

    result, context, native, frame = native_bundle
    if frequency == "24h":
        native = native.model_copy(update={"frequency": frequency})
    else:
        frame["date"] = pd.date_range("2024-01-01", periods=len(frame), freq=frequency, tz="UTC")
        native = fit_arima(
            frame.iloc[:32],
            time_column="date",
            target="value",
            frequency=frequency,
            parameters=result.candidates[0].parameters,
        )
    reference = save(with_native(result, native), context)
    restored, _ = load_native(reference, context)
    pd.testing.assert_frame_equal(restored.forecast(8), native.forecast(8), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("native_bundle", ["statsmodels.arima"], indirect=True)
def test_equivalent_offset_timezone_native_fit_roundtrips(native_bundle):
    from gmldf.model_lifecycle.serializers import load_native

    result, context, _, frame = native_bundle
    frame["date"] = frame["date"].dt.tz_convert("Etc/GMT-2")
    native = fit_arima(
        frame.iloc[:32],
        time_column="date",
        target="value",
        frequency="D",
        parameters=result.candidates[0].parameters,
    )
    original_predictions = native.forecast(8)
    reference = save(with_native(result, native), context)
    restored, _ = load_native(reference, context)
    pd.testing.assert_frame_equal(
        restored.forecast(8), original_predictions, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_public_predictor_reuses_exact_loaded_model_without_fitting(native_bundle, monkeypatch):
    from gmldf.automl.candidates import arima, naive
    from gmldf.core.types import DatasetRef, PredictionResult
    from gmldf.model_lifecycle.local import load

    result, context, native, frame = native_bundle
    reference = save(result, context)
    context = context.model_copy(
        update={"allowed_capabilities": [*context.allowed_capabilities, "local_forecast_predict"]}
    )

    def forbidden(*args, **kwargs):
        pytest.fail("prediction must never fit")

    monkeypatch.setattr(arima, "fit_arima", forbidden)
    monkeypatch.setattr(naive, "fit_naive", forbidden)
    predictor = load(reference, context)
    future = frame[["date"]].iloc[32:].reset_index(drop=True)
    before = future.copy(deep=True)
    dataset = DatasetRef(
        id="future",
        engine="pandas",
        materialization="memory",
        row_count=8,
        columns=result.feature_signature,
        source_uri="file:///approved/future.csv",
        source_version="v2",
    ).with_handle(future)
    predicted = predictor.predict(dataset)
    assert isinstance(predicted, PredictionResult)
    assert predicted.model == predictor.model == reference
    assert predictor.feature_signature == tuple(result.feature_signature)
    assert predictor.fit == result.evaluated_fit
    assert predictor.fit.cutoff == native.cutoff
    assert predicted.predictions.row_count == 8
    assert predicted.predictions.source_uri == dataset.source_uri
    assert predicted.predictions.source_version == "v2"
    pd.testing.assert_frame_equal(
        predicted.predictions.handle, native.forecast(8), rtol=1e-12, atol=1e-12
    )
    pd.testing.assert_frame_equal(future, before)
    assert "_native" not in repr(predictor)


@pytest.mark.parametrize(
    "change",
    [
        "empty",
        "missing",
        "extra",
        "duplicate",
        "metadata",
        "nullable",
        "row_count",
        "naive_time",
        "string_time",
        "null",
        "gap",
        "past",
        "reordered",
        "engine",
        "unbound",
    ],
)
def test_invalid_inference_input_fails_before_forecast_or_fit(native_bundle, change, monkeypatch):
    from gmldf.automl.candidates.naive import NaiveModel
    from gmldf.core.types import DatasetRef
    from gmldf.model_lifecycle.local import load

    result, context, _, frame = native_bundle
    reference = save(result, context)
    context = context.model_copy(
        update={"allowed_capabilities": [*context.allowed_capabilities, "local_forecast_predict"]}
    )
    predictor = load(reference, context)
    future = frame[["date"]].iloc[32:].reset_index(drop=True)
    columns = result.feature_signature
    updates = {}
    if change == "empty":
        future = future.iloc[:0]
    elif change == "missing":
        future = future.rename(columns={"date": "other"})
    elif change == "extra":
        future["target"] = 1.0
    elif change == "duplicate":
        future = pd.concat([future, future], axis=1)
    elif change == "metadata":
        columns = [columns[0].model_copy(update={"dtype": "string"})]
    elif change == "nullable":
        columns = [columns[0].model_copy(update={"nullable": True})]
    elif change == "row_count":
        updates["row_count"] = 7
    elif change == "naive_time":
        future["date"] = future["date"].dt.tz_localize(None)
    elif change == "string_time":
        future["date"] = future["date"].astype(str)
    elif change == "null":
        future.loc[0, "date"] = pd.NaT
    elif change == "gap":
        future.loc[1, "date"] += pd.Timedelta(days=1)
    elif change == "past":
        future["date"] -= pd.Timedelta(days=1)
    elif change == "reordered":
        future = future.iloc[::-1]
    elif change == "engine":
        updates["engine"] = "polars"
    dataset = DatasetRef(
        id="future", engine="pandas", materialization="memory", columns=columns, row_count=8
    ).with_handle(None if change == "unbound" else future)
    dataset = dataset.model_copy(update=updates)
    monkeypatch.setattr(
        NaiveModel,
        "forecast",
        lambda *args, **kwargs: pytest.fail("invalid input reached forecast"),
    )
    with pytest.raises(FrameworkError) as caught:
        predictor.predict(dataset)
    assert caught.value.error.code == (
        "CAPABILITY_UNSUPPORTED" if change == "engine" else "DATA_INVALID"
    )


def test_prediction_permission_is_required_before_loading_a_model(native_bundle, monkeypatch):
    from gmldf.model_lifecycle import local

    result, context, _, _ = native_bundle
    reference = save(result, context)
    monkeypatch.setattr(
        local, "read_bundle", lambda *args: pytest.fail("read before prediction approval")
    )
    with pytest.raises(FrameworkError) as caught:
        local.load(reference, context)
    assert caught.value.error.code == "POLICY_DENIED"


@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_loaded_refit_identity_keeps_scores_on_evaluated_artifact(native_bundle):
    from gmldf.core.types import DatasetRef, FitData
    from gmldf.model_lifecycle.local import load, read_bundle

    result, context, _, frame = native_bundle
    evaluated = save(result, context)
    parameters = result.candidates[0].parameters
    options = dict(time_column="date", target="value", frequency="D")
    native = (
        fit_arima(frame, parameters=parameters, **options)
        if parameters
        else fit_naive(frame, **options)
    )
    profile = ARIMA if parameters else NAIVE_LAST
    pipeline = serialize_pipeline(native, result.candidates[0], profile.dependencies)
    reference = result.model.model_copy(
        update={"uri": "memory://run/refit", "version": "refit", "checksum": pipeline.checksum}
    )
    refitted = result.model_copy(
        update={
            "pipeline": pipeline,
            "evaluated_model": evaluated,
            "refit_model": reference,
            "model": reference,
            "assessment": result.assessment.model_copy(update={"model": evaluated}),
            "refit_fit": FitData(dataset_ids=["raw"], row_count=40, cutoff=native.cutoff),
        }
    )
    published = save(refitted, context)
    context = context.model_copy(
        update={"allowed_capabilities": [*context.allowed_capabilities, "local_forecast_predict"]}
    )
    predictor = load(published, context)
    future = pd.DataFrame({"date": native.future_dates(3)})
    data = DatasetRef(
        id="future", engine="pandas", materialization="memory", columns=result.feature_signature
    ).with_handle(future)
    predicted = predictor.predict(data)
    assert predicted.model == published != evaluated
    assert predictor.fit.row_count == 40
    assert predictor.fit.cutoff == frame["date"].iloc[-1]
    pd.testing.assert_frame_equal(
        predicted.predictions.handle, native.forecast(3), rtol=1e-12, atol=1e-12
    )
    metadata = read_bundle(published, context).training_result
    assert metadata.assessment.model == metadata.evaluated_model == evaluated
    assert metadata.assessment.test_score == result.assessment.test_score
    assert metadata.evaluated_fit == result.evaluated_fit


@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_public_load_and_prediction_do_not_import_automl_orchestration(native_bundle):
    import subprocess
    import sys
    import textwrap

    result, context, _, _ = native_bundle
    reference = save(result, context)
    context = context.model_copy(
        update={"allowed_capabilities": [*context.allowed_capabilities, "local_forecast_predict"]}
    )
    script = textwrap.dedent("""
        import importlib.abc, sys
        blocked = tuple("gmldf.automl."+name for name in ("search", "selection", "assessment", "workers", "forecasting", "forecast_data", "default_spaces"))
        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith(blocked):
                    raise RuntimeError("orchestration imported by predictor")
        sys.meta_path.insert(0, Blocker())
        from gmldf.core.types import ArtifactRef, DatasetRef, RunContext
        from gmldf.model_lifecycle.local import load
        import pandas as pd
        predictor = load(ArtifactRef.model_validate_json(sys.argv[1]), RunContext.model_validate_json(sys.argv[2]))
        frame = pd.DataFrame({"date":pd.date_range("2024-02-02", periods=3, freq="D", tz="UTC")})
        dataset = DatasetRef(id="future",engine="pandas",materialization="memory",columns=list(predictor.feature_signature)).with_handle(frame)
        assert predictor.predict(dataset).predictions.row_count == 3
        assert not any(name.startswith(blocked) for name in sys.modules)
    """)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            reference.model_dump_json(),
            context.model_dump_json(),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_uri_resolution_feeds_existing_native_loader_without_changing_predictions(native_bundle):
    from gmldf.model_lifecycle.local import resolve
    from gmldf.model_lifecycle.serializers import load_native

    result, context, native, _ = native_bundle
    reference = save(result, context)
    resolved = resolve(reference.uri, context)
    assert resolved == reference
    restored, metadata = load_native(resolved, context)
    pd.testing.assert_frame_equal(restored.forecast(8), native.forecast(8), rtol=1e-12, atol=1e-12)
    assert metadata.model == resolved
    assert metadata.assessment.model == resolved


@pytest.mark.parametrize("format", ["csv", "parquet"])
@pytest.mark.parametrize("native_bundle", ["naive.last", "statsmodels.arima"], indirect=True)
def test_real_saved_model_inference_workflow_uses_its_origin_without_fitting(
    native_bundle, tmp_path, monkeypatch, format
):
    from gmldf.automl.candidates import arima, naive
    from gmldf.core.config import validate_config
    from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter
    from gmldf.model_lifecycle import local
    from gmldf.processing.pandas import PandasEngine
    from gmldf.workflow.providers import ProviderSet
    from gmldf.workflow.runner import run

    result, context, native, _ = native_bundle
    reference = save(result, context)
    dates = native.future_dates(3)
    (tmp_path / "future.csv").write_text(
        "date\n" + "".join(date.strftime("%Y-%m-%d") + "\n" for date in dates)
    )
    config = validate_config(
        {
            "schema_version": 1,
            "name": "real-inference",
            "kind": "infer",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "input_dataset": "future",
            "model": {"uri": reference.uri},
            "sources": [
                {
                    "id": "future",
                    "connector": "csv",
                    "location": str(tmp_path / "future.csv"),
                    "columns": {"date": "timestamp"},
                    "options": {
                        "encoding": "utf-8",
                        "delimiter": ",",
                        "null_values": ["NULL"],
                        "date_formats": {"date": "%Y-%m-%d"},
                        "utc": True,
                    },
                }
            ],
            "steps": [],
            "outputs": [
                {
                    "id": "out",
                    "dataset": "ml.predictions",
                    "connector": "csv",
                    "location": str(tmp_path / "predictions.csv"),
                    "options": {
                        "encoding": "utf-8",
                        "delimiter": ",",
                        "null_value": "NULL",
                        "date_formats": {"timestamp": "%Y-%m-%dT%H:%M:%S%z"},
                    },
                }
            ],
        }
    )
    if format == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(pd.DataFrame({"date": dates}), preserve_index=False)
        assert table.schema.field("date").nullable is True
        pq.write_table(table, tmp_path / "future.parquet")
        values = config.model_dump()
        values["sources"][0].update(
            connector="parquet", location=str(tmp_path / "future.parquet"), options={}
        )
        config = validate_config(values)
    context = context.model_copy(
        update={
            "identity": context.identity.model_copy(update={"run_id": "inference"}),
            "allowed_capabilities": [
                *context.allowed_capabilities,
                "local_forecast_predict",
                "pandas_csv_read",
                "pandas_csv_write_new",
            ],
        }
    )
    providers = ProviderSet(
        readers={"csv": PandasCSVReader()},
        writers={"csv": PandasCSVWriter()},
        processing=PandasEngine(),
        lifecycle=local,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("inference refitted a model")

    monkeypatch.setattr(naive, "fit_naive", forbidden)
    monkeypatch.setattr(arima, "fit_arima", forbidden)
    if hasattr(native, "parameters"):
        from statsmodels.tsa.arima.model import ARIMA as NativeARIMA

        monkeypatch.setattr(NativeARIMA, "fit", forbidden)
    if format == "parquet":
        from gmldf.data_io.parquet import PandasParquetReader

        providers = ProviderSet(
            readers={"parquet": PandasParquetReader()},
            writers=providers.writers,
            processing=providers.processing,
            lifecycle=local,
        )
        context = context.model_copy(
            update={"allowed_capabilities": [*context.allowed_capabilities, "pandas_parquet_read"]}
        )
    completed = run(config, context, providers)
    assert completed.status == "succeeded", completed.errors
    assert completed.artifacts == [reference]
    assert completed.training is None and completed.trials == []
    output = pd.read_csv(tmp_path / "predictions.csv")
    assert pd.to_datetime(output["timestamp"], utc=True).to_list() == dates.to_list()
    assert output["prediction"].to_list() == pytest.approx(
        native.forecast(3)["prediction"].to_list(), rel=1e-12, abs=1e-12
    )
    assert completed.writes[0].row_count == 3
