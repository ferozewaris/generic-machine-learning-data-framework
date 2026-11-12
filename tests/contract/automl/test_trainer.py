import math
from pathlib import Path

import pandas as pd
import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext, RunIdentity
from gmldf.model_lifecycle.local import save


@pytest.fixture
def training_inputs(tmp_path):
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=40, tz="UTC"),
            "value": [10.0 + i * 0.2 + math.sin(i) for i in range(40)],
        }
    )
    data = DatasetRef(
        id="raw",
        engine="pandas",
        materialization="memory",
        columns=[
            ColumnSpec(name="date", dtype="timestamp"),
            ColumnSpec(name="value", dtype="float64"),
        ],
    ).with_handle(frame)
    spec = MLSpec(
        task="forecasting",
        algorithms=[{"name": "naive.last"}],
        evaluation={"metric": "mae"},
        tuning={"max_trials": 1, "timeout_seconds": 30.0, "seed": 42},
        time_column="date",
        target="value",
        frequency="D",
        horizon=8,
        split={
            "method": "temporal_holdout",
            "train_end": "2024-01-24T00:00:00Z",
            "validation_end": "2024-02-01T00:00:00Z",
            "test_end": "2024-02-09T00:00:00Z",
        },
    )
    context = RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root=tmp_path.as_uri(),
        allowed_capabilities=["pandas_naive_last", "pandas_arima", "local_model_bundle_save"],
        artifact_saver=save,
    )
    return data, spec, context


@pytest.mark.parametrize("algorithm", ["naive.last", "statsmodels.arima"])
@pytest.mark.parametrize("refit", [False, True])
def test_real_trainer_composes_existing_phases_and_returned_model_policy(
    training_inputs, algorithm, refit
):
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs
    candidate = {"name": algorithm}
    if algorithm == "statsmodels.arima":
        candidate["parameters"] = {"order": [1, 0, 0], "trend": "c"}
    spec = MLSpec.model_validate(
        {**spec.model_dump(), "algorithms": [candidate], "refit_on_all_data": refit}
    )
    result = LocalForecastTrainer().train(data, spec, context)
    assert result.candidates[0].algorithm == algorithm
    assert len(result.candidates) == 1
    assert result.assessment.model == result.evaluated_model
    assert result.evaluated_fit.row_count == 32
    assert result.assessment_fit_count == 1
    assert result.predictions.row_count == 8
    assert result.predictions.handle is not None
    assert Path(context.artifact_root.removeprefix("file://")).is_dir()
    if refit:
        assert result.model == result.refit_model != result.evaluated_model
        assert result.refit_fit.row_count == 40
        assert result.refit_fit_count == 1
    else:
        assert result.model == result.evaluated_model
        assert result.refit_model is None


@pytest.mark.parametrize(
    "change",
    [
        "unlisted",
        "parameters",
        "metric",
        "features",
        "groups",
        "missing_time",
        "missing_target",
        "same_columns",
        "frequency",
        "missing_split",
        "window",
        "horizon",
    ],
)
def test_trainer_preflight_rejects_invalid_intent_without_probing_or_data(
    training_inputs, change, monkeypatch
):
    from gmldf.automl import local

    _, spec, context = training_inputs
    update = {}
    if change == "unlisted":
        update["algorithms"] = [{"name": "unlisted"}]
    elif change == "parameters":
        update["algorithms"] = [{"name": "naive.last", "parameters": {"guess": 1}}]
    elif change == "metric":
        update["evaluation"] = {"metric": "rmse"}
    elif change == "features":
        update["features"] = ["other"]
    elif change == "groups":
        update["group_columns"] = ["group"]
    elif change == "missing_time":
        update["time_column"] = None
    elif change == "missing_target":
        update["target"] = None
    elif change == "same_columns":
        update["target"] = "date"
    elif change == "frequency":
        update["frequency"] = "0D"
    elif change == "missing_split":
        update["split"] = {}
    elif change == "window":
        update["split"] = {**spec.split, "train_end": "2024-01-25T00:00:00Z"}
    else:
        update["horizon"] = 7
    spec = MLSpec.model_validate({**spec.model_dump(), **update})
    monkeypatch.setattr(
        local, "require_worker_support", lambda *a: pytest.fail("invalid intent reached probe")
    )
    with pytest.raises((ConfigError, FrameworkError)):
        local.LocalForecastTrainer().validate(spec, context)


def test_trainer_requires_real_save_callback_before_any_search(training_inputs, monkeypatch):
    from gmldf.automl import local
    from gmldf.automl.base import TrainingFailure

    data, spec, context = training_inputs
    context = context.model_copy(update={"artifact_saver": None})
    monkeypatch.setattr(
        local, "search_forecasts", lambda *a, **kw: pytest.fail("search without save provider")
    )
    with pytest.raises(TrainingFailure) as caught:
        local.LocalForecastTrainer().train(data, spec, context)
    assert caught.value.error.code == "CAPABILITY_UNSUPPORTED"
    assert caught.value.completed is None
    assert caught.value.trials == ()
    assert caught.value.cancelled is False


@pytest.mark.parametrize("refit_failure", [False, True])
def test_trainer_failure_retains_known_trials_and_completed_evaluated_artifacts(
    training_inputs, refit_failure
):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs
    calls = []

    def saver(result, context):
        if not refit_failure or result.refit_model is not None:
            raise RuntimeError("PRIVATE-SAVER-ERROR")
        reference = save(result, context)
        calls.append(reference)
        return reference

    context = context.model_copy(update={"artifact_saver": saver})
    spec = spec.model_copy(update={"refit_on_all_data": refit_failure})
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(data, spec, context)
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert len(caught.value.trials) == 1
    assert caught.value.trials[0].status == "succeeded"
    assert "PRIVATE" not in str(caught.value)
    if refit_failure:
        assert caught.value.completed.model == caught.value.completed.evaluated_model == calls[0]
        assert caught.value.completed.refit_model is None
    else:
        assert caught.value.completed is None
    assert caught.value.cancelled is False


def test_cancelled_trainer_reports_confirmed_stop_without_starting_search(
    training_inputs, monkeypatch
):
    from gmldf.automl import local
    from gmldf.automl.base import TrainingFailure

    data, spec, context = training_inputs
    context = context.model_copy(update={"cancelled": lambda: True})
    monkeypatch.setattr(
        local, "search_forecasts", lambda *a, **kw: pytest.fail("search after cancellation")
    )
    with pytest.raises(TrainingFailure) as caught:
        local.LocalForecastTrainer().train(data, spec, context)
    assert caught.value.cancelled is True
    assert caught.value.error.code == "RESOURCE_LIMIT"
    assert caught.value.trials == ()
    assert caught.value.completed is None


def test_one_budget_object_is_shared_by_every_training_phase(training_inputs, monkeypatch):
    from gmldf.automl import local

    data, spec, context = training_inputs
    budgets = []
    for name in ("search_forecasts", "assess_forecast", "publish_assessment", "refit_forecast"):
        original = getattr(local, name)

        def record(*args, _original=original, **kwargs):
            budgets.append(kwargs["budget"])
            return _original(*args, **kwargs)

        monkeypatch.setattr(local, name, record)
    local.LocalForecastTrainer().train(data, spec, context)
    assert len(budgets) == 4
    assert all(budget is budgets[0] for budget in budgets)
    assert 0 < budgets[0].remaining() < spec.tuning.timeout_seconds


def test_valid_training_preflight_does_not_require_save_callback_or_fit(
    training_inputs, monkeypatch, tmp_path
):
    from gmldf.automl import local

    _, spec, context = training_inputs
    monkeypatch.setattr(local, "search_forecasts", lambda *a, **kw: pytest.fail("preflight fit"))
    local.LocalForecastTrainer().validate(spec, context.model_copy(update={"artifact_saver": None}))
    assert list(tmp_path.iterdir()) == []


def test_shared_data_failure_preserves_safe_code_without_claiming_a_model(training_inputs):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs
    frame = data.handle.copy(deep=True)
    frame.loc[0, "value"] = float("nan")
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(data.with_handle(frame), spec, context)
    assert caught.value.error.code == "DATA_INVALID"
    assert caught.value.completed is None
    assert caught.value.trials == ()
    assert caught.value.cancelled is False


def test_late_refit_cancellation_exposes_the_latest_completed_result(training_inputs):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs
    saved = []

    def saver(result, ctx):
        reference = save(result, ctx)
        saved.append(reference)
        return reference

    context = context.model_copy(
        update={"artifact_saver": saver, "cancelled": lambda: len(saved) == 2}
    )
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(
            data, spec.model_copy(update={"refit_on_all_data": True}), context
        )
    assert caught.value.cancelled is True
    assert caught.value.completed.evaluated_model == saved[0]
    assert caught.value.completed.model == caught.value.completed.refit_model == saved[1]
    assert caught.value.trials == tuple(caught.value.completed.candidates)


def test_naive_trainer_does_not_import_unlisted_optional_backends(training_inputs):
    import subprocess
    import sys
    import textwrap

    data, spec, context = training_inputs
    script = textwrap.dedent("""
        import importlib.abc, sys
        blocked = {'statsmodels','sklearn','xgboost','prophet','pyspark','mlflow'}
        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in blocked:
                    raise RuntimeError('unlisted optional backend imported')
        sys.meta_path.insert(0,Blocker())
        import pandas as pd
        from gmldf.automl.local import LocalForecastTrainer
        from gmldf.core.config import MLSpec
        from gmldf.core.types import DatasetRef, RunContext
        from gmldf.model_lifecycle.local import save
        frame = pd.DataFrame({'date':pd.date_range('2024-01-01',periods=40,tz='UTC'),'value':[float(i) for i in range(40)]})
        data = DatasetRef.model_validate_json(sys.argv[1]).with_handle(frame)
        spec = MLSpec.model_validate_json(sys.argv[2])
        context = RunContext.model_validate_json(sys.argv[3]).model_copy(update={'artifact_saver':save})
        result = LocalForecastTrainer().train(data,spec,context)
        assert result.model == result.evaluated_model
        assert len(result.candidates)==1 and result.candidates[0].algorithm=='naive.last'
        assert not any(name.split('.')[0] in blocked for name in sys.modules)
    """)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            script,
            data.model_dump_json(),
            spec.model_dump_json(),
            context.model_dump_json(),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_all_native_candidates_failed_is_execution_failure_with_trial_evidence(training_inputs):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer

    data, spec, context = training_inputs
    spec = MLSpec.model_validate(
        {
            **spec.model_dump(),
            "algorithms": [
                {
                    "name": "statsmodels.arima",
                    "parameters": {"order": [2, 1, 2], "trend": "t", "maxiter": 1},
                }
            ],
        }
    )
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(data, spec, context)
    assert caught.value.error.code == "EXECUTION_FAILED"
    assert len(caught.value.trials) == 1
    assert caught.value.trials[0].status == "failed"
    assert caught.value.completed is None
    assert caught.value.cancelled is False


@pytest.mark.parametrize("refit", [False, True])
def test_direct_trainer_retains_committed_publication_failure_evidence(
    training_inputs, monkeypatch, refit
):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.core import local_files

    data, spec, context = training_inputs
    original = local_files.TemporaryDirectory
    attempts = []

    class FailedFinalization:
        def __init__(self, *args, **kwargs):
            self.temporary = original(*args, **kwargs)
            attempts.append(self)
            self.fail = len(attempts) == (2 if refit else 1)

        def __enter__(self):
            return self.temporary.__enter__()

        def __exit__(self, kind, value, traceback):
            self.temporary.__exit__(kind, value, traceback)
            if kind is None and self.fail:
                raise OSError("PRIVATE")

    monkeypatch.setattr(local_files, "TemporaryDirectory", FailedFinalization)
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(
            data, spec.model_copy(update={"refit_on_all_data": refit}), context
        )
    failure = caught.value
    assert failure.error.code == "OUTPUT_INCOMPLETE"
    assert failure.completed is not None
    assert failure.completed.model == (
        failure.completed.refit_model if refit else failure.completed.evaluated_model
    )
    assert failure.completed.assessment.model == failure.completed.evaluated_model
    assert len(failure.artifact_writes) == 1
    assert failure.artifact_writes[0].commit_status == "committed"
    assert failure.artifact_writes[0].destination == failure.completed.model.uri
    assert failure.trials == tuple(failure.completed.candidates)
    assert "PRIVATE" not in str(failure)


def test_direct_publication_failure_rejects_a_foreign_producing_run_safely(training_inputs):
    from gmldf.automl.base import TrainingFailure
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.core.types import WriteReceipt
    from gmldf.model_lifecycle.base import SaveFailure

    data, spec, context = training_inputs

    def saver(result, ctx):
        reference = result.model.model_copy(
            update={"uri": ctx.artifact_root + "/foreign.zip", "producing_run_id": "foreign"}
        )
        raise SaveFailure(
            WriteReceipt(
                output_id="model_bundle",
                destination=reference.uri,
                mode="error_if_exists",
                commit_status="committed",
                commit_id="version-2",
            ),
            reference,
        )

    context = context.model_copy(update={"artifact_saver": saver})
    with pytest.raises(TrainingFailure) as caught:
        LocalForecastTrainer().train(data, spec, context)
    assert caught.value.error.code == "OUTPUT_INCOMPLETE"
    assert caught.value.completed is None
    assert caught.value.artifact_writes == ()
    assert len(caught.value.trials) == 1
