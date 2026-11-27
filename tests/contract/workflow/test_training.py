"""Contract fakes are confined here; production requires explicitly supplied providers."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from gmldf.core.capabilities import Capability
from gmldf.core.config import ConfigError, validate_config
from gmldf.core.errors import FrameworkError
from gmldf.core.types import RunContext, RunIdentity
from gmldf.workflow.providers import ProviderSet


def capability(id, operation, **kwargs):
    return Capability(
        id=id, operation=operation, engine="pandas", profile="local", status="verified", **kwargs
    )


@pytest.fixture
def supplied(tmp_path):
    events = []

    def forbidden(*args, **kwargs):
        pytest.fail("preflight accessed data, fitted or saved a model")

    workflow = validate_config(
        {
            "schema_version": 1,
            "name": "training-contract",
            "kind": "train",
            "engine": "pandas",
            "execution": {"profile": "local"},
            "input_dataset": "prepared",
            "sources": [{"id": "raw", "connector": "csv", "location": str(tmp_path / "input.csv")}],
            "steps": [
                {
                    "id": "prepared",
                    "operation": "select",
                    "inputs": ["raw"],
                    "params": {"columns": ["date", "value"]},
                }
            ],
            "outputs": [
                {
                    "id": "test_predictions",
                    "dataset": "ml.test_predictions",
                    "connector": "csv",
                    "location": str(tmp_path / "predictions.csv"),
                }
            ],
            "ml": {
                "task": "forecasting",
                "algorithms": [{"name": "naive.last"}],
                "evaluation": {"metric": "mae"},
                "tuning": {"max_trials": 1, "timeout_seconds": 30.0},
                "time_column": "date",
                "target": "value",
                "frequency": "D",
                "horizon": 2,
                "split": {
                    "method": "temporal_holdout",
                    "train_end": "2024-01-06T00:00:00Z",
                    "validation_end": "2024-01-08T00:00:00Z",
                    "test_end": "2024-01-10T00:00:00Z",
                },
            },
        }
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
        allowed_capabilities=["read", "write", "select", "fit", "save"],
    )
    reader = SimpleNamespace(
        capabilities=(capability("read", "read", connector="csv", format="csv"),),
        validate=lambda source, ctx: events.append("validate_source"),
        read=forbidden,
    )
    writer = SimpleNamespace(
        capabilities=(
            capability("write", "write", connector="csv", format="csv", mode="error_if_exists"),
        ),
        validate=lambda sink, ctx: events.append("validate_output"),
        write=forbidden,
    )
    processing = SimpleNamespace(
        capabilities=(capability("select", "select"),),
        validate_step=lambda step, ctx: events.append("validate_step"),
        transform=forbidden,
    )
    trainer = SimpleNamespace(
        capabilities=(capability("fit", "fit", task="forecasting", algorithm="naive.last"),),
        validate=lambda spec, ctx: events.append("validate_training"),
        train=forbidden,
    )
    lifecycle = SimpleNamespace(
        capabilities=(capability("save", "save"),),
        validate_save=lambda ctx: events.append("validate_save"),
        save=forbidden,
    )
    return workflow, context, reader, writer, processing, trainer, lifecycle, events


def provider_set(supplied, **changes):
    _, _, reader, writer, processing, trainer, lifecycle, _ = supplied
    return ProviderSet(
        **{
            "readers": {"csv": reader},
            "writers": {"csv": writer},
            "processing": processing,
            "trainer": trainer,
            "lifecycle": lifecycle,
            **changes,
        }
    )


def test_training_provider_preflight_validates_every_contract_without_execution(supplied):
    workflow, context, *_, events = supplied
    provider_set(supplied).validate(workflow, context)
    assert events == [
        "validate_training",
        "validate_save",
        "validate_source",
        "validate_step",
        "validate_output",
    ]


@pytest.mark.parametrize("missing", ["trainer", "lifecycle", "input_dataset"])
def test_missing_training_provider_or_named_input_rejects_before_data(supplied, missing):
    workflow, context, *_, events = supplied
    changes = {}
    if missing == "input_dataset":
        workflow = workflow.model_copy(update={"input_dataset": None})
    else:
        changes[missing] = None
    with pytest.raises((ConfigError, FrameworkError)) as caught:
        provider_set(supplied, **changes).validate(workflow, context)
    path = caught.value.path if isinstance(caught.value, ConfigError) else caught.value.error.path
    assert path == ("input_dataset" if missing == "input_dataset" else "providers." + missing)
    assert events == []


@pytest.mark.parametrize("invalid", ["training", "save"])
def test_provider_intent_failure_occurs_before_source_access(supplied, invalid):
    workflow, context, _, _, _, trainer, lifecycle, events = supplied

    def fail(*args):
        raise FrameworkError(
            "CAPABILITY_UNSUPPORTED", path="ml" if invalid == "training" else "artifact_root"
        )

    if invalid == "training":
        trainer.validate = fail
    else:
        lifecycle.validate_save = fail
    with pytest.raises(FrameworkError):
        provider_set(supplied).validate(workflow, context)
    assert "validate_source" not in events


def test_data_only_provider_validation_does_not_require_or_inspect_ml_providers(supplied):
    workflow, context, *_, events = supplied
    values = workflow.model_dump()
    values.update(kind="data", ml=None, input_dataset=None)
    values["outputs"][0]["dataset"] = "prepared"
    workflow = validate_config(values)
    provider_set(supplied, trainer=object(), lifecycle=object()).validate(workflow, context)
    assert events == ["validate_source", "validate_step", "validate_output"]


def test_provider_contract_imports_do_not_load_implementations_or_backends():
    script = """
import sys
from gmldf.automl.base import Trainer
from gmldf.model_lifecycle.base import ModelLifecycle
from gmldf.workflow.providers import ProviderSet
assert not any(name.split('.')[0] in {'pandas','numpy','statsmodels','sklearn','pyspark','mlflow'} for name in sys.modules)
assert not any(name.startswith(('gmldf.automl.search','gmldf.automl.assessment','gmldf.model_lifecycle.local','gmldf.execution')) for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=10
    )
    assert completed.returncode == 0, completed.stderr


@pytest.fixture
def executing(supplied):
    from gmldf.core.types import ArtifactRef, DatasetRef, TrainingResult, WriteReceipt

    workflow, context, reader, writer, processing, trainer, lifecycle, events = supplied
    native = object()

    def dataset(name):
        return DatasetRef(
            id=name, engine="pandas", columns=[], materialization="memory"
        ).with_handle(native)

    def save(result, ctx):
        events.append("save_refit" if result.refit_model else "save_evaluated")
        return result.model.model_copy(
            update={"uri": ctx.artifact_root + "/" + result.model.version + ".zip"}
        )

    def train(data, spec, ctx):
        events.append("train_" + data.id)
        assert data.handle is native
        assert spec == workflow.ml
        evaluated = ArtifactRef(
            uri="memory://run/evaluated",
            version="evaluated",
            kind="model",
            checksum="sha256:" + "a" * 64,
            producing_run_id=ctx.identity.run_id,
        )
        result = TrainingResult(
            evaluated_model=evaluated,
            model=evaluated,
            assessment={
                "model": evaluated,
                "metric": "mae",
                "greater_is_better": False,
                "validation_score": 1.0,
                "test_score": 2.0,
            },
            candidates=[
                {
                    "trial_id": "trial",
                    "algorithm": "naive.last",
                    "status": "succeeded",
                    "parameters": {},
                    "validation_score": 1.0,
                }
            ],
            resolved_search=[{"algorithm": "naive.last", "defaults_version": "1", "domain": {}}],
            feature_signature=[],
            evaluated_fit={"dataset_ids": [data.id], "row_count": 8},
            predictions=dataset("predictions"),
        )
        result = result.with_model_reference(ctx.artifact_saver(result, ctx))
        if spec.refit_on_all_data:
            refit = evaluated.model_copy(update={"uri": "memory://run/refit", "version": "refit"})
            result = result.model_copy(
                update={"model": refit, "refit_model": refit, "refit_fit": result.evaluated_fit}
            )
            result = result.with_model_reference(ctx.artifact_saver(result, ctx))
        return result

    reader.read = lambda source, ctx: dataset(source.id)
    processing.transform = lambda data, steps, ctx: dataset(steps[0].id)
    trainer.train = train
    lifecycle.save = save

    def write(data, sink, ctx):
        events.append("write_" + sink.id)
        assert data.handle is native
        return WriteReceipt(
            output_id=sink.id,
            destination="file:///tmp/predictions.csv",
            mode=sink.mode,
            commit_status="committed",
        )

    writer.write = write
    return supplied


@pytest.mark.parametrize("refit", [False, True])
def test_training_workflow_preserves_named_input_prediction_handle_and_model_roles(
    executing, refit
):
    from gmldf.workflow.runner import run

    workflow, context, *_, events = executing
    workflow.ml.refit_on_all_data = refit
    result = run(workflow, context, provider_set(executing))
    assert result.status == "succeeded"
    assert [stage.stage_id for stage in result.stages] == [
        "source_0",
        "step_0",
        "training",
        "output_0",
    ]
    assert result.training.assessment.model == result.training.evaluated_model
    assert result.training.assessment.test_score == 2.0
    assert result.trials == result.training.candidates
    assert result.artifacts == [result.training.evaluated_model] + (
        [result.training.refit_model] if refit else []
    )
    assert (result.training.refit_model is not None) is refit
    assert result.training.model == (
        result.training.refit_model if refit else result.training.evaluated_model
    )
    assert result.writes[0].commit_status == "committed"
    assert events[-3:] == (
        ["save_evaluated", "save_refit", "write_test_predictions"]
        if refit
        else ["train_prepared", "save_evaluated", "write_test_predictions"]
    )
    assert context.artifact_saver is None


@pytest.mark.parametrize("failure", ["assessment", "save", "output"])
def test_required_training_failures_cannot_report_success(executing, failure):
    from gmldf.workflow.runner import run

    workflow, context, _, writer, _, trainer, lifecycle, events = executing

    def fail(*args):
        raise FrameworkError("OUTPUT_INCOMPLETE" if failure != "assessment" else "EXECUTION_FAILED")

    if failure == "assessment":
        trainer.train = fail
    elif failure == "save":
        lifecycle.save = fail
    else:
        writer.write = fail
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert len(result.errors) == 1
    if failure == "output":
        assert result.training is not None
        assert len(result.artifacts) == 1
        assert result.stages[-1].status == "failed"
    else:
        assert result.training is None
        assert result.stages[-1].status == "skipped"
        assert "write_test_predictions" not in events


def test_failed_training_input_skips_training_and_predictions(executing):
    from gmldf.workflow.runner import run

    workflow, context, reader, *_, events = executing

    def fail(*args):
        raise FrameworkError("DATA_INVALID")

    reader.read = fail
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert [stage.status for stage in result.stages] == ["failed", "skipped", "skipped", "skipped"]
    assert "train_prepared" not in events
    assert result.training is None


@pytest.mark.parametrize("cancelled", [False, True])
def test_late_training_failure_preserves_completed_artifacts_without_exporting_predictions(
    executing, cancelled
):
    from gmldf.automl.base import TrainingFailure
    from gmldf.core.errors import ErrorInfo
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, trainer, _, events = executing
    original = trainer.train

    def fail(data, spec, ctx):
        completed = original(data, spec, ctx)
        raise TrainingFailure(
            ErrorInfo(code="RESOURCE_LIMIT" if cancelled else "EXECUTION_FAILED"),
            completed=completed,
            trials=completed.candidates,
            cancelled=cancelled,
        )

    trainer.train = fail
    result = run(workflow, context, provider_set(executing))
    assert result.status == ("cancelled" if cancelled else "failed")
    assert result.stages[-2].status == ("cancelled" if cancelled else "failed")
    assert result.stages[-1].status == "skipped"
    assert len(result.artifacts) == 1
    assert result.training.model == result.artifacts[0]
    assert result.trials == result.training.candidates
    assert bool(result.errors) is (not cancelled)
    assert "write_test_predictions" not in events


@pytest.mark.parametrize(
    "invalid", ["type", "refit", "metric", "engine", "algorithm", "model_role", "trial_evidence"]
)
def test_invalid_training_provider_result_fails_safely_before_prediction_output(executing, invalid):
    from gmldf.automl.base import TrainingFailure
    from gmldf.core.errors import ErrorInfo
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, trainer, _, events = executing
    original = trainer.train

    def train(data, spec, ctx):
        result = original(data, spec, ctx)
        if invalid == "type":
            return object()
        if invalid == "refit":
            result = result.model_copy(
                update={"model": result.evaluated_model, "refit_model": None, "refit_fit": None}
            )
        elif invalid == "metric":
            result = result.model_copy(
                update={"assessment": result.assessment.model_copy(update={"metric": "rmse"})}
            )
        elif invalid == "engine":
            result = result.model_copy(
                update={"predictions": result.predictions.model_copy(update={"engine": "spark"})}
            )
        elif invalid == "algorithm":
            result = result.model_copy(
                update={
                    "candidates": [
                        result.candidates[0].model_copy(update={"algorithm": "unlisted"})
                    ]
                }
            )
        elif invalid == "model_role":
            result = result.model_copy(
                update={"model": result.model.model_copy(update={"version": "foreign"})}
            )
        else:
            raise TrainingFailure(ErrorInfo(code="EXECUTION_FAILED"), completed=result, trials=())
        return result

    if invalid == "refit":
        workflow.ml.refit_on_all_data = True
    trainer.train = train
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert result.errors[0].code == "DATA_INVALID"
    assert result.stages[-1].status == "skipped"
    assert "write_test_predictions" not in events


def test_training_failure_preserves_independent_data_output(executing):
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, trainer, _, events = executing
    values = workflow.model_dump()
    values["outputs"].append({**values["outputs"][0], "id": "raw_copy", "dataset": "raw"})
    workflow = validate_config(values)

    def fail(*args):
        raise FrameworkError("EXECUTION_FAILED")

    trainer.train = fail
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert [write.output_id for write in result.writes] == ["raw_copy"]
    assert result.stages[-2].status == "skipped"
    assert result.stages[-1].status == "succeeded"
    assert events[-1] == "write_raw_copy"


@pytest.fixture
def real_training(supplied, tmp_path):
    from gmldf.automl.local import LocalForecastTrainer
    from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter
    from gmldf.model_lifecycle import local
    from gmldf.processing.pandas import PandasEngine

    workflow, context, *_ = supplied
    values = workflow.model_dump()
    values["sources"][0].update(
        columns={"date": "timestamp", "value": "float64"},
        options={
            "encoding": "utf-8",
            "delimiter": ",",
            "null_values": ["NULL"],
            "date_formats": {"date": "%Y-%m-%d"},
            "utc": True,
        },
    )
    values["outputs"][0]["options"] = {
        "encoding": "utf-8",
        "delimiter": ",",
        "null_value": "NULL",
        "date_formats": {"timestamp": "%Y-%m-%dT%H:%M:%S%z"},
    }
    providers = ProviderSet(
        readers={"csv": PandasCSVReader()},
        writers={"csv": PandasCSVWriter()},
        processing=PandasEngine(),
        trainer=LocalForecastTrainer(),
        lifecycle=local,
    )
    context = context.model_copy(
        update={
            "allowed_capabilities": [
                "pandas_csv_read",
                "pandas_csv_write_new",
                "pandas_select",
                "pandas_naive_last",
                "local_model_bundle_save",
            ]
        }
    )
    (tmp_path / "input.csv").write_text(
        "date,value\n" + "".join(f"2024-01-{i + 1:02},{i}.0\n" for i in range(10))
    )
    return validate_config(values), context, providers


@pytest.mark.parametrize("refit", [False, True])
def test_real_csv_training_workflow_publishes_models_and_untouched_test_predictions(
    real_training, tmp_path, refit
):
    import pandas as pd

    from gmldf.workflow.runner import run

    workflow, context, providers = real_training
    workflow.ml.refit_on_all_data = refit
    result = run(workflow, context, providers)
    assert result.status == "succeeded", result.errors
    assert result.training.assessment.test_score == 1.5
    assert result.training.evaluated_fit.row_count == 8
    assert result.training.evaluated_fit.dataset_ids == ["prepared"]
    assert result.training.predictions.handle["prediction"].to_list() == [7.0, 7.0]
    assert pd.read_csv(tmp_path / "predictions.csv")["prediction"].to_list() == [7.0, 7.0]
    assert len(list(tmp_path.glob("*.gmldf.zip"))) == (2 if refit else 1)
    assert result.training.model == (
        result.training.refit_model if refit else result.training.evaluated_model
    )
    assert result.training.assessment.model == result.training.evaluated_model
    if refit:
        assert result.training.refit_fit.row_count == 10


def test_real_trainer_invalid_intent_rejects_before_reading_source(real_training, tmp_path):
    from gmldf.workflow.runner import run

    workflow, context, providers = real_training
    workflow.ml.horizon = 3
    (tmp_path / "input.csv").unlink()
    with pytest.raises(ConfigError) as caught:
        run(workflow, context, providers)
    assert caught.value.path == "ml.split"
    assert not (tmp_path / "predictions.csv").exists()
    assert list(tmp_path.glob("*.gmldf.zip")) == []


@pytest.mark.parametrize(
    "change",
    [
        {"uri": "file://user:SENTINEL@host/model.zip"},
        {"checksum": "SENTINEL"},
        {"checksum": 123},
        {"version": ""},
    ],
)
def test_invalid_lifecycle_reference_is_never_retained_or_exposed(executing, change, recwarn):
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, _, lifecycle, _ = executing
    original = lifecycle.save
    lifecycle.save = lambda result, ctx: original(result, ctx).model_copy(update=change)
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert result.errors[0].code == "OUTPUT_INCOMPLETE"
    assert result.artifacts == []
    assert "SENTINEL" not in result.model_dump_json()
    assert not recwarn
    assert result.stages[-1].status == "skipped"


@pytest.mark.parametrize("invalid", ["trials", "cancelled"])
def test_invalid_training_failure_payload_cannot_escape_or_claim_cancellation(executing, invalid):
    from gmldf.automl.base import TrainingFailure
    from gmldf.core.errors import ErrorInfo
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, trainer, _, _ = executing

    def fail(*args):
        raise TrainingFailure(
            ErrorInfo(code="EXECUTION_FAILED"),
            trials=[object()] if invalid == "trials" else (),
            cancelled="false" if invalid == "cancelled" else False,
        )

    trainer.train = fail
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert result.errors[0].code == "DATA_INVALID"
    assert result.trials == []
    assert result.training is None
    assert result.stages[-2].status == "failed"


def test_failed_trial_cannot_claim_an_unlisted_algorithm(executing):
    from gmldf.automl.base import TrainingFailure
    from gmldf.core.errors import ErrorInfo
    from gmldf.core.types import CandidateRecord
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, trainer, _, _ = executing

    def fail(*args):
        trial = CandidateRecord(
            trial_id="trial",
            algorithm="unlisted",
            status="failed",
            parameters={},
            error=ErrorInfo(code="EXECUTION_FAILED"),
        )
        raise TrainingFailure(ErrorInfo(code="EXECUTION_FAILED"), trials=[trial])

    trainer.train = fail
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert result.errors[0].code == "DATA_INVALID"
    assert result.trials == []
    assert "unlisted" not in result.model_dump_json()


def test_preflight_returns_only_selected_capabilities_for_runtime_identity(supplied):
    workflow, context, _, _, _, trainer, _, _ = supplied
    trainer.capabilities += (
        capability("unused_fit", "fit", task="forecasting", algorithm="unused"),
    )
    selected = provider_set(supplied).validate(workflow, context)
    assert [item.id for item in selected] == ["read", "select", "write", "fit", "save"]


@pytest.mark.parametrize("refit", [False, True])
@pytest.mark.parametrize(
    "phase,status",
    [
        ("before_publish", "not_committed"),
        ("after_commit", "committed"),
        ("uncertain_publish", "unknown"),
    ],
)
def test_model_publication_failures_keep_receipts_and_confirmed_roles(
    real_training, monkeypatch, tmp_path, refit, phase, status
):
    from pathlib import Path

    from gmldf.core import local_files
    from gmldf.workflow.runner import run

    workflow, context, providers = real_training
    workflow.ml.refit_on_all_data = refit
    target = 2 if refit else 1
    attempts = []
    if phase == "before_publish":
        original = Path.write_bytes

        def fail_write(path, content):
            if path.name == "output":
                attempts.append(path)
                if len(attempts) == target:
                    raise OSError("PRIVATE-WRITE")
            return original(path, content)

        monkeypatch.setattr(Path, "write_bytes", fail_write)
    elif phase == "after_commit":
        original = local_files.TemporaryDirectory

        class FailedFinalization:
            def __init__(self, *args, **kwargs):
                self.temporary = original(*args, **kwargs)
                attempts.append(self)
                self.fail = len(attempts) == target

            def __enter__(self):
                return self.temporary.__enter__()

            def __exit__(self, kind, value, traceback):
                self.temporary.__exit__(kind, value, traceback)
                if kind is None and self.fail:
                    raise OSError("PRIVATE-CLEANUP")

        monkeypatch.setattr(local_files, "TemporaryDirectory", FailedFinalization)
    else:
        original = local_files.os.link

        def uncertain_link(*args, **kwargs):
            original(*args, **kwargs)
            attempts.append(args)
            if len(attempts) == target:
                raise OSError("PRIVATE-LINK-RESULT")

        monkeypatch.setattr(local_files.os, "link", uncertain_link)
    result = run(workflow, context, providers)
    assert result.status == "failed"
    assert result.errors[0].code == "OUTPUT_INCOMPLETE"
    assert result.writes == []
    assert result.stages[-1].status == "skipped"
    assert len(result.artifact_writes) == 1
    receipt = result.artifact_writes[0]
    assert receipt.commit_status == status
    assert receipt.retry_safety == ("unknown" if status == "unknown" else "never")
    assert len(result.artifacts) == int(refit) + int(status == "committed")
    assert len(result.trials) == 1 and result.trials[0].status == "succeeded"
    assert "PRIVATE" not in result.model_dump_json()
    if refit or status == "committed":
        assert result.training is not None
        assert result.training.assessment.model == result.training.evaluated_model
        if refit and status == "committed":
            assert (
                result.training.model
                == result.training.refit_model
                != result.training.evaluated_model
            )
        else:
            assert result.training.model == result.training.evaluated_model
            assert result.training.refit_model is None
    else:
        assert result.training is None
    if status == "committed":
        assert result.artifacts[-1].uri == receipt.destination
        assert result.artifacts[-1].checksum == receipt.commit_id
    if status == "unknown":
        assert len(list(tmp_path.glob("*.gmldf.zip"))) == target
        assert all(reference.uri != receipt.destination for reference in result.artifacts)
    assert not (tmp_path / "predictions.csv").exists()


def test_trainer_cannot_hide_a_required_publication_failure_by_returning_completed_metadata(
    executing,
):
    from gmldf.automl.base import TrainingFailure
    from gmldf.core.types import WriteReceipt
    from gmldf.model_lifecycle.base import SaveFailure
    from gmldf.workflow.runner import run

    workflow, context, _, _, _, trainer, lifecycle, events = executing
    original_save, original_train = lifecycle.save, trainer.train

    def fail(result, ctx):
        reference = original_save(result, ctx)
        raise SaveFailure(
            WriteReceipt(
                output_id="model_bundle",
                destination=reference.uri,
                mode="error_if_exists",
                commit_status="committed",
                commit_id=reference.checksum,
            ),
            reference,
        )

    def swallow(*args):
        try:
            return original_train(*args)
        except TrainingFailure as cause:
            return cause.completed

    lifecycle.save, trainer.train = fail, swallow
    result = run(workflow, context, provider_set(executing))
    assert result.status == "failed"
    assert result.errors[0].code == "OUTPUT_INCOMPLETE"
    assert result.training is not None
    assert len(result.artifact_writes) == 1
    assert "write_test_predictions" not in events


def test_confirmed_cancellation_during_training_preflight_returns_terminal_state(
    real_training, monkeypatch
):
    from gmldf.data_io.csv import PandasCSVReader
    from gmldf.workflow.runner import run

    workflow, context, providers = real_training
    context = context.model_copy(update={"cancelled": lambda: True})
    monkeypatch.setattr(
        PandasCSVReader, "read", lambda *args: pytest.fail("read after preflight cancellation")
    )
    result = run(workflow, context, providers)
    assert result.status == "cancelled"
    assert result.reason == "cancelled"
    assert result.errors == []
    assert result.artifacts == [] and result.artifact_writes == []
    assert result.training is None and result.trials == []
    assert result.stages[0].stage_id == "preflight"
    assert result.stages[0].status == "cancelled"


@pytest.mark.parametrize("invalid", ["malformed", "required_degraded"])
def test_tracking_provider_cannot_report_required_failure_as_workflow_success(executing, invalid):
    from gmldf.core.config import TrackingSpec
    from gmldf.core.types import TrackingReport
    from gmldf.workflow.runner import run

    workflow, context, *_ = executing
    workflow.tracking = TrackingSpec(
        uri="http://127.0.0.1:5000", experiment="contract", mode="required"
    )
    context = context.model_copy(
        update={"allowed_capabilities": context.allowed_capabilities + ["track"]}
    )
    value = (
        object()
        if invalid == "malformed"
        else TrackingReport(
            status="degraded", error={"code": "EXECUTION_FAILED", "path": "tracking"}
        )
    )
    tracker = SimpleNamespace(
        capabilities=(capability("track", "track"),),
        validate=lambda context: None,
        track=lambda *args, **kwargs: value,
    )
    observed = run(workflow, context, provider_set(executing, tracker=tracker))
    assert observed.status == "failed" and observed.tracking.status == "failed"
    assert observed.errors[-1].path == "tracking"
    assert observed.writes[0].commit_status == "committed"


def test_tracking_capability_denial_happens_before_source_access(supplied):
    from gmldf.core.config import TrackingSpec

    workflow, context, *_ = supplied
    workflow.tracking = TrackingSpec(
        uri="http://127.0.0.1:5000", experiment="contract", mode="required"
    )
    tracker = SimpleNamespace(
        capabilities=(capability("track", "track"),),
        validate=lambda context: None,
    )
    with pytest.raises(FrameworkError, match="POLICY_DENIED"):
        provider_set(supplied, tracker=tracker).validate(workflow, context)
