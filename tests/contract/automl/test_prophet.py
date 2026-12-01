import math

import pandas as pd
import pytest

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError


def history():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01T01:00:00.123456Z", periods=120, freq="2h"),
            "value": [3 + i * 0.5 + (i % 3) * 0.01 for i in range(120)],
        }
    )


def fit(frame, **parameters):
    from gmldf.automl.candidates.prophet import fit_prophet

    return fit_prophet(
        frame,
        time_column="date",
        target="value",
        frequency="2h",
        parameters={"n_changepoints": 5, **parameters},
        seed=42,
    )


def test_native_prophet_maps_explicit_columns_and_preserves_utc_origin_without_mutation(
    monkeypatch,
):
    from prophet import Prophet
    from prophet.serialize import model_from_json, model_to_json

    from gmldf.automl.candidates.prophet import ProphetModel

    data = history()
    original = data.copy(deep=True)
    model = fit(data)
    predicted = model.forecast(3)
    assert (
        predicted["timestamp"].to_list()
        == pd.date_range(data.date.iloc[-1] + pd.Timedelta(hours=2), periods=3, freq="2h").to_list()
    )
    assert predicted["prediction"].map(math.isfinite).all()
    assert predicted["prediction"].to_list() == pytest.approx([63, 63.5, 64], abs=0.1)
    assert len(model.native.history) == 120 and model.seed == 42
    assert model.native.history.ds.dt.tz is None
    pd.testing.assert_frame_equal(original, data)
    state = model_to_json(model.native)
    restored = ProphetModel.model_validate_json(model.model_dump_json())
    restored._native = model_from_json(state)

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(Prophet, "fit", forbidden)
    pd.testing.assert_frame_equal(restored.forecast(3), predicted)
    data["value"] = -9999
    pd.testing.assert_frame_equal(model.forecast(3), predicted)
    assert "history" not in model.model_dump_json()


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_changepoints": -1},
        {"changepoint_prior_scale": 0.0},
        {"changepoint_range": 1.1},
        {"seasonality_prior_scale": float("nan")},
        {"growth": "logistic"},
        {"weekly_seasonality": "auto"},
        {"weekly_seasonality": True},
        {"holidays": []},
        {"mcmc_samples": 10},
        {"maxiter": 0},
        {"stan_backend": "anything"},
    ],
)
def test_prophet_rejects_invalid_or_unsupported_settings_before_data_access(parameters):
    with pytest.raises(ConfigError):
        fit(None, **parameters)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "bad", 2**60 + 1])
def test_prophet_rejects_invalid_targets_before_fit(bad, monkeypatch):
    from prophet import Prophet

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_validation")

    monkeypatch.setattr(Prophet, "fit", forbidden)
    data = history()
    data["value"] = pd.Series([bad] * 120)
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        fit(data)


def test_prophet_native_fit_errors_are_safe(monkeypatch):
    from prophet import Prophet

    def fail(*args, **kwargs):
        raise RuntimeError("SECRET training data")

    monkeypatch.setattr(Prophet, "fit", fail)
    with pytest.raises(FrameworkError, match="EXECUTION_FAILED") as caught:
        fit(history())
    assert "SECRET" not in str(caught.value)


def training_inputs(root, refit=False):
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.core.config import MLSpec
    from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
    from gmldf.model_lifecycle import local

    frame = history()
    spec = MLSpec.model_validate(
        {
            "task": "forecasting",
            "time_column": "date",
            "target": "value",
            "frequency": "2h",
            "horizon": 15,
            "algorithms": [
                {
                    "name": "prophet",
                    "parameters": {"n_changepoints": 5},
                    "search_space": {"changepoint_prior_scale": [0.01, 0.1]},
                }
            ],
            "evaluation": {"metric": "mae"},
            "tuning": {"max_trials": 2, "timeout_seconds": 30.0, "seed": 42},
            "split": {
                "method": "temporal_holdout",
                "train_end": frame.date.iloc[89].isoformat(),
                "validation_end": frame.date.iloc[104].isoformat(),
                "test_end": frame.date.iloc[119].isoformat(),
            },
            "refit_on_all_data": refit,
        }
    )
    data = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        row_count=120,
        columns=[
            ColumnSpec(name="date", dtype="timestamp"),
            ColumnSpec(name="value", dtype="float64"),
        ],
    ).with_handle(frame)
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=root.as_uri(),
        trusted_artifact_roots=[root.as_uri()],
        artifact_saver=local.save,
        allowed_capabilities=[c.id for c in LocalForecastTrainer.capabilities]
        + [c.id for c in local.capabilities],
    )
    return data, spec, context


@pytest.mark.parametrize("refit", [False, True])
def test_prophet_uses_bounded_shared_search_assessment_and_json_reload(
    tmp_path, refit, monkeypatch
):
    from prophet import Prophet

    from gmldf.automl.default_spaces import resolve_search
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.model_lifecycle import local

    data, spec, context = training_inputs(tmp_path, refit)
    (domain,) = resolve_search(spec)
    assert domain.defaults_version == "prophet.v1" and domain.domain["changepoint_prior_scale"] == [
        0.01,
        0.1,
    ]
    result = LocalForecastTrainer().train(data, spec, context)
    assert len(result.candidates) == 2 and all(
        r.algorithm == "prophet" and r.fit_count == 1 and r.status == "succeeded"
        for r in result.candidates
    )
    assert result.evaluated_fit.row_count == 105 and result.predictions.row_count == 15
    assert result.assessment.test_score < 0.1
    assert result.assessment.validation_score == min(r.validation_score for r in result.candidates)
    assert result.pipeline.format == "gmldf.prophet.json.v1" and not result.pipeline.preprocessing
    assert result.assessment.model == result.evaluated_model
    if refit:
        assert (
            result.refit_model == result.model != result.evaluated_model
            and result.refit_fit.row_count == 120
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(Prophet, "fit", forbidden)
    loaded = local.load(result.model, context)
    from gmldf.core.types import DatasetRef

    inputs = DatasetRef(
        id="future",
        engine="pandas",
        materialization="memory",
        row_count=3,
        columns=result.feature_signature,
    ).with_handle(
        pd.DataFrame(
            {"date": pd.date_range(loaded.fit.cutoff + pd.Timedelta(hours=2), periods=3, freq="2h")}
        )
    )
    predicted = loaded.predict(inputs)
    assert predicted.predictions.row_count == 3
    assert predicted.predictions.handle["prediction"].map(math.isfinite).all()


def test_prophet_cancellation_preserves_trial_and_leaves_no_artifact(tmp_path):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs(tmp_path)
    stopped = False

    def record(event):
        nonlocal stopped
        if event.kind == "trial" and event.event == "succeeded":
            stopped = True

    context = context.model_copy(update={"cancelled": lambda: stopped, "event_recorder": record})
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(data, spec, context)
    assert caught.value.cancelled and len(caught.value.trials) == 1
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))


def test_prophet_constant_target_reload_and_explicit_seasonalities(tmp_path):
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.core.config import MLSpec
    from gmldf.model_lifecycle import local

    data, spec, context = training_inputs(tmp_path)
    data.handle["value"] = 7.0
    values = spec.model_dump()
    values["algorithms"] = [
        {"name": "prophet", "parameters": {"n_changepoints": 0, "weekly_seasonality": 2}}
    ]
    values["tuning"]["max_trials"] = 1
    result = LocalForecastTrainer().train(data, MLSpec.model_validate(values), context)
    loaded = local.load(result.model, context)
    assert loaded._native.forecast(3)["prediction"].to_list() == pytest.approx([7.0] * 3)


def test_prophet_failed_native_fit_is_recorded_without_publication(tmp_path):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.core.config import MLSpec

    data, spec, context = training_inputs(tmp_path)
    values = spec.model_dump()
    values["algorithms"] = [{"name": "prophet", "parameters": {"changepoint_prior_scale": 1e-300}}]
    values["tuning"]["max_trials"] = 1
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(data, MLSpec.model_validate(values), context)
    assert len(caught.value.trials) == 1 and caught.value.trials[0].status == "failed"
    assert caught.value.trials[0].error.path == "ml.algorithms"
    assert caught.value.completed is None and not list(tmp_path.glob("*.gmldf.zip"))


def test_prophet_test_targets_cannot_change_validation_selection(tmp_path):
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, first_context = training_inputs(tmp_path / "first")
    first = LocalForecastTrainer().train(data, spec, first_context)
    changed = data.handle.copy(deep=True)
    changed.loc[105:, "value"] *= -100
    _, _, second_context = training_inputs(tmp_path / "second")
    second = LocalForecastTrainer().train(data.with_handle(changed), spec, second_context)
    assert [(r.parameters, r.validation_score) for r in first.candidates] == [
        (r.parameters, r.validation_score) for r in second.candidates
    ]
    assert first.pipeline.selected_trial_id == second.pipeline.selected_trial_id
    assert first.assessment.test_score != second.assessment.test_score


@pytest.fixture(scope="module")
def saved_prophet(tmp_path_factory):
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs(tmp_path_factory.mktemp("prophet-state"))
    return LocalForecastTrainer().train(data, spec, context), context


@pytest.mark.parametrize("field", ["seed", "growth", "history_dates", "parameters"])
def test_prophet_loader_rejects_republished_inconsistent_native_json(saved_prophet, field):
    import json

    from gmldf.core.types import ArtifactRef
    from gmldf.model_lifecycle import local
    from gmldf.model_lifecycle.bundles import checksum

    result, context = saved_prophet
    state = json.loads(result.pipeline.content)
    if field == "seed":
        state["model"]["seed"] = 7
    elif field == "growth":
        state["native"]["growth"] = "flat"
    elif field == "history_dates":
        state["native"]["history_dates"] = state["native"]["history_dates"].replace(
            "2024-01-01", "2024-01-02"
        )
    else:
        state["native"]["params"]["k"] = [[float("nan")]]
    content = json.dumps(state).encode()
    payload = result.pipeline.model_copy(update={"checksum": checksum(content)}).with_content(
        content
    )
    reference = ArtifactRef(
        uri="memory://run/changed",
        kind="model",
        version=payload.checksum,
        checksum=payload.checksum,
        producing_run_id="run",
    )
    changed = result.model_copy(
        update={
            "pipeline": payload,
            "model": reference,
            "evaluated_model": reference,
            "assessment": result.assessment.model_copy(update={"model": reference}),
        }
    )
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        local.load(local.save(changed, context), context)


def test_prophet_json_load_requires_trusted_root_before_native_deserialization(
    saved_prophet, monkeypatch
):
    from prophet import serialize

    from gmldf.model_lifecycle import local

    result, context = saved_prophet

    def forbidden(*args, **kwargs):
        raise AssertionError("unapproved_native_state")

    monkeypatch.setattr(serialize, "model_from_json", forbidden)
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        local.load(result.model, context.model_copy(update={"trusted_artifact_roots": []}))
