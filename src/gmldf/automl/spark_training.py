"""Bounded native Spark search with held-out assessment and immutable model bundles."""

from itertools import product
from math import prod
from time import monotonic

from gmldf.automl.base import TrainingFailure, publish_result
from gmldf.automl.candidates.spark_ml import CAPABILITIES, DEPENDENCIES, fit_spark, score_spark
from gmldf.automl.candidates.spark_persistence import serialize_spark_pipeline
from gmldf.automl.classification import classification_features
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.regression import regression_features
from gmldf.automl.selection import select_winner
from gmldf.automl.spark_data import split_spark_data, validate_spark_spec
from gmldf.automl.spark_workers import require_spark_session, run_in_spark
from gmldf.automl.supervised_training import _reference
from gmldf.automl.workers import TrainingBudget, TrainingStopped
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import METRIC_DIRECTIONS, ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.events import RunEvents
from gmldf.core.secrets import public_error
from gmldf.core.types import Assessment, CandidateRecord, FitData, TrainingResult

PREPROCESS = Capability(
    id="spark_preprocess",
    operation="preprocess",
    engine="spark",
    profile="local",
    status="verified",
    dependencies=DEPENDENCIES,
    install_extra="spark_ml",
)


class SparkTrainer:
    capabilities = (*CAPABILITIES, PREPROCESS)

    def _prepare(self, spec, context):
        try:
            spec = MLSpec.model_validate(spec.model_dump())
        except (ValueError, AttributeError) as cause:
            raise ConfigError("ml", "valid_ml_spec_required") from cause
        budget = TrainingBudget(context, spec.tuning.timeout_seconds)
        budget.check()
        validate_spark_spec(spec)
        features = (
            classification_features(spec)
            if spec.task == "classification"
            else regression_features(spec)
        )
        if features.selector != "none" or features.categorical_imputation != "none":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.preprocessing")
        domains = resolve_search(spec, engine="spark")
        registry = CapabilityRegistry(self.capabilities)
        for algorithm in spec.algorithms:
            registry.require(
                CapabilityRequest(
                    operation="fit",
                    engine="spark",
                    profile="local",
                    task=spec.task,
                    algorithm=algorithm.name,
                ),
                allowed=context.allowed_capabilities,
                path="ml.algorithms",
            )
        registry.require(
            CapabilityRequest(operation="preprocess", engine="spark", profile="local"),
            allowed=context.allowed_capabilities,
            path="ml.preprocessing",
        )
        require_spark_session(context.engine_session)
        return spec, features, domains, budget

    def validate(self, spec, context):
        try:
            self._prepare(spec, context)
        except TrainingStopped as cause:
            raise TrainingFailure(
                public_error(cause), cancelled=cause.reason == "cancelled"
            ) from cause

    def train(self, dataset, spec, context):
        records, completed = [], None
        try:
            spec, features, domains, budget = self._prepare(spec, context)
            if context.artifact_saver is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.artifact_saver")
            session = context.engine_session

            def work(function, *args):
                return run_in_spark(function, *args, session=session, budget=budget)

            # Original cancellation/deadline remain enforced by the enclosing owned job group.
            worker_context = context.model_copy(
                update={
                    "cancelled": None,
                    "deadline": None,
                    "artifact_saver": None,
                    "event_recorder": None,
                    "credential_resolver": None,
                }
            )
            split = work(split_spark_data, dataset, spec)
            events = RunEvents(context, engine="spark", profile="local")
            total = min(
                spec.tuning.max_trials,
                sum(prod(len(v) for v in d.domain.values()) for d in domains),
            )
            for domain in domains:
                for values in product(*domain.domain.values()):
                    if len(records) >= spec.tuning.max_trials:
                        break
                    budget.check()
                    parameters = dict(zip(domain.domain, values, strict=True))
                    trial_id = f"trial_{len(records)}"
                    started = monotonic()
                    details = dict(
                        kind="trial",
                        trial_id=trial_id,
                        algorithm=domain.algorithm,
                        metric=spec.evaluation.metric,
                        progress_total=total,
                    )
                    events.emit("training", "started", progress_completed=len(records), **details)
                    try:
                        score = work(
                            _trial,
                            split,
                            spec,
                            features,
                            domain.algorithm,
                            parameters,
                            worker_context,
                        )
                    except TrainingStopped:
                        raise
                    except FrameworkError as cause:
                        records.append(
                            CandidateRecord(
                                trial_id=trial_id,
                                algorithm=domain.algorithm,
                                defaults_version=domain.defaults_version,
                                parameters=parameters,
                                status="failed",
                                error=cause.error,
                                seed=spec.tuning.seed,
                                split_id=split.split_id,
                                fit_count=1 if cause.error.path == "ml.fit" else None,
                                duration_seconds=monotonic() - started,
                            )
                        )
                        events.emit(
                            "training",
                            "failed",
                            progress_completed=len(records),
                            error=cause.error,
                            **details,
                        )
                        if cause.error.code != "EXECUTION_FAILED" or cause.error.path != "ml.fit":
                            raise
                    else:
                        records.append(
                            CandidateRecord(
                                trial_id=trial_id,
                                algorithm=domain.algorithm,
                                defaults_version=domain.defaults_version,
                                parameters=parameters,
                                status="succeeded",
                                validation_score=score,
                                seed=spec.tuning.seed,
                                split_id=split.split_id,
                                fit_count=1,
                                duration_seconds=monotonic() - started,
                            )
                        )
                        events.emit(
                            "training",
                            "succeeded",
                            progress_completed=len(records),
                            score=score,
                            **details,
                        )
                if len(records) >= spec.tuning.max_trials:
                    break
            budget.check()
            selected = select_winner(
                records, greater_is_better=METRIC_DIRECTIONS[spec.evaluation.metric]
            )
            if selected is None:
                raise FrameworkError("EXECUTION_FAILED", path="ml.algorithms")
            training = dataset.model_copy(
                update={"row_count": split.train.row_count + split.validation.row_count}
            ).with_handle(split.train.handle.unionByName(split.validation.handle))
            started = monotonic()
            model, payload, predictions, score = work(
                _assess, training, split.test, spec, features, selected, worker_context
            )
            reference = _reference(payload, context.identity.run_id, "evaluated")
            prepared = TrainingResult(
                evaluated_model=reference,
                model=reference,
                assessment=Assessment(
                    model=reference,
                    metric=spec.evaluation.metric,
                    greater_is_better=METRIC_DIRECTIONS[spec.evaluation.metric],
                    validation_score=selected.validation_score,
                    test_score=score,
                ),
                candidates=records,
                resolved_search=domains,
                feature_signature=list(model.input_signature),
                evaluated_fit=_fit_data(dataset, model.fit_rows),
                predictions=predictions,
                pipeline=payload,
                assessment_fit_count=1,
                assessment_duration_seconds=monotonic() - started,
            )
            completed = publish_result(prepared, context)
            budget.check()
            if spec.refit_on_all_data:
                started = monotonic()
                model, payload = work(_refit, dataset, spec, features, selected, worker_context)
                if list(model.input_signature) != completed.feature_signature:
                    raise FrameworkError("DATA_INVALID", path="ml.refit.signature")
                reference = _reference(payload, context.identity.run_id, "refit")
                prepared = TrainingResult.model_validate(
                    {
                        **completed.model_dump(),
                        "predictions": completed.predictions,
                        "pipeline": payload,
                        "model": reference,
                        "refit_model": reference,
                        "refit_fit": _fit_data(dataset, model.fit_rows),
                        "refit_fit_count": 1,
                        "refit_duration_seconds": monotonic() - started,
                    }
                )
                completed = publish_result(prepared, context, previous=completed)
                budget.check()
            return completed
        except TrainingFailure:
            raise
        except Exception as cause:
            raise TrainingFailure(
                public_error(cause),
                trials=records,
                completed=completed,
                cancelled=isinstance(cause, TrainingStopped) and cause.reason == "cancelled",
            ) from cause


def _fit_data(dataset, rows):
    return FitData(
        dataset_ids=[dataset.id],
        row_count=rows,
        source_versions={dataset.id: dataset.source_version}
        if dataset.source_version is not None
        else {},
    )


def _fit(dataset, spec, features, algorithm, parameters, context):
    return fit_spark(
        dataset,
        task=spec.task,
        algorithm=algorithm,
        target=spec.target,
        features=features,
        parameters=parameters,
        context=context,
    )


def _trial(split, spec, features, algorithm, parameters, context):
    model = _fit(split.train, spec, features, algorithm, parameters, context)
    return score_spark(model, split.validation, target=spec.target, metric=spec.evaluation.metric)


def _assess(training, test, spec, features, selected, context):
    model, payload = _refit(training, spec, features, selected, context)
    score = score_spark(model, test, target=spec.target, metric=spec.evaluation.metric)
    return model, payload, model.predict(test), score


def _refit(dataset, spec, features, selected, context):
    model = _fit(dataset, spec, features, selected.algorithm, selected.parameters, context)
    payload = serialize_spark_pipeline(model, selected, session=context.engine_session)
    return model, payload
