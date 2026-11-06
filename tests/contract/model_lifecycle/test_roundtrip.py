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
