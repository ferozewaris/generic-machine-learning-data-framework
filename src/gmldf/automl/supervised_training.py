"""Shared bounded supervised trial, assessment and publication orchestration."""

import hashlib
import pickle
from dataclasses import replace
from itertools import product
from math import prod
from time import monotonic

from gmldf.automl.base import TrainingFailure, publish_result
from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.sklearn_classification import fit_classifier
from gmldf.automl.candidates.sklearn_regression import fit_regressor
from gmldf.automl.candidates.xgboost import DEPENDENCIES as XGBOOST_DEPENDENCIES
from gmldf.automl.candidates.xgboost import fit_xgboost, native_xgboost
from gmldf.automl.classification import (
    classification_score,
)
from gmldf.automl.default_spaces import resolve_search
from gmldf.automl.regression import regression_score
from gmldf.automl.selection import select_winner
from gmldf.automl.workers import (
    TrainingBudget,
    TrainingStopped,
    require_worker_support,
    run_in_worker,
)
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.config import METRIC_DIRECTIONS, ConfigError, MLSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.events import RunEvents
from gmldf.core.secrets import public_error
from gmldf.core.types import (
    ArtifactRef,
    Assessment,
    CandidateRecord,
    ColumnSpec,
    DatasetRef,
    FitData,
    FoldScore,
    PipelinePayload,
    TrainingResult,
)
from gmldf.processing.preprocessing import SKLEARN_DEPENDENCIES


class _CVTrialError(FrameworkError):
    def __init__(self, error, folds, fit_count):
        super().__init__(**error.model_dump(exclude={"message"}))
        self.fold_scores = folds
        self.fit_count = fit_count


class SupervisedTrainer:
    def _prepare(self, spec, context):
        try:
            spec = MLSpec.model_validate(spec.model_dump())
        except (ValueError, AttributeError) as cause:
            raise ConfigError("ml", "valid_ml_spec_required") from cause
        budget = TrainingBudget(context, spec.tuning.timeout_seconds)
        budget.check()
        self.validate_spec(spec)
        features = self.feature_spec(spec)
        domains = resolve_search(spec)
        registry = CapabilityRegistry(self.capabilities)
        for algorithm in spec.algorithms:
            registry.require(
                CapabilityRequest(
                    operation="fit",
                    engine="pandas",
                    profile="local",
                    task=self.task,
                    algorithm=algorithm.name,
                ),
                allowed=context.allowed_capabilities,
                path="ml.algorithms",
            )
            if algorithm.name.startswith("xgboost."):
                if spec.tuning.seed is not None and not 0 <= spec.tuning.seed < 2**32:
                    raise ConfigError("ml.tuning.seed", "supported_random_seed_required")
                native_xgboost()
        registry.require(
            CapabilityRequest(operation="preprocess", engine="pandas", profile="local"),
            allowed=context.allowed_capabilities,
            path="ml.preprocessing",
        )
        require_worker_support(budget)
        return spec, features, domains, budget

    def validate(self, spec, context):
        try:
            self._prepare(spec, context)
        except TrainingStopped as cause:
            raise TrainingFailure(
                public_error(cause), cancelled=cause.reason == "cancelled"
            ) from cause

    def train(self, dataset, spec, context) -> TrainingResult:
        records, completed = [], None
        try:
            spec, features, domains, budget = self._prepare(spec, context)
            if context.artifact_saver is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.artifact_saver")
            split = self.split(dataset, spec)
            budget.check()
            worker_context = context.model_copy(
                update={
                    "engine_session": None,
                    "credential_resolver": None,
                    "cancelled": None,
                    "event_recorder": None,
                    "artifact_saver": None,
                }
            )
            events = RunEvents(context, engine="pandas", profile="local")
            total = min(
                spec.tuning.max_trials,
                sum(prod(len(values) for values in d.domain.values()) for d in domains),
            )
            for domain in domains:
                for values in product(*domain.domain.values()):
                    if len(records) >= spec.tuning.max_trials:
                        break
                    budget.check()
                    parameters = dict(zip(domain.domain, values, strict=True))
                    trial_id = f"trial_{len(records)}"
                    started = monotonic()
                    details = {
                        "kind": "trial",
                        "trial_id": trial_id,
                        "algorithm": domain.algorithm,
                        "metric": spec.evaluation.metric,
                        "progress_total": total,
                    }
                    events.emit("training", "started", progress_completed=len(records), **details)
                    try:
                        fold_scores, fit_count = [], 1
                        if getattr(split, "folds", ()):
                            score, fold_scores, fit_count, error = run_in_worker(
                                _cv_trial_score,
                                self.task,
                                split.folds,
                                split.target,
                                features,
                                domain.algorithm,
                                parameters,
                                spec.evaluation.metric,
                                getattr(split, "classes", ()),
                                getattr(split, "positive_label", None),
                                worker_context,
                                spec.tuning.seed,
                                getattr(split, "time_column", None),
                                budget=budget,
                            )
                            if error is not None:
                                raise _CVTrialError(error, fold_scores, fit_count)
                        else:
                            score = run_in_worker(
                                _trial_score,
                                self.task,
                                split.train,
                                split.validation,
                                split.target,
                                features,
                                domain.algorithm,
                                parameters,
                                spec.evaluation.metric,
                                getattr(split, "classes", ()),
                                getattr(split, "positive_label", None),
                                worker_context,
                                spec.tuning.seed,
                                budget=budget,
                            )
                    except FrameworkError as cause:
                        record = CandidateRecord(
                            trial_id=trial_id,
                            algorithm=domain.algorithm,
                            defaults_version=domain.defaults_version,
                            parameters=parameters,
                            status="failed",
                            error=cause.error,
                            seed=spec.tuning.seed,
                            fit_count=getattr(
                                cause, "fit_count", 1 if cause.error.path == "ml.fit" else None
                            ),
                            fold_scores=getattr(cause, "fold_scores", []),
                            split_id=split.split_id,
                            duration_seconds=monotonic() - started,
                        )
                        records.append(record)
                        events.emit(
                            "training",
                            "failed",
                            error=record.error,
                            progress_completed=len(records),
                            duration_seconds=record.duration_seconds,
                            **details,
                        )
                        if cause.error.code != "EXECUTION_FAILED" or cause.error.path != "ml.fit":
                            raise
                    else:
                        record = CandidateRecord(
                            trial_id=trial_id,
                            algorithm=domain.algorithm,
                            defaults_version=domain.defaults_version,
                            parameters=parameters,
                            status="succeeded",
                            validation_score=score,
                            seed=spec.tuning.seed,
                            fit_count=fit_count,
                            fold_scores=fold_scores,
                            split_id=split.split_id,
                            duration_seconds=monotonic() - started,
                        )
                        records.append(record)
                        events.emit(
                            "training",
                            "succeeded",
                            score=score,
                            progress_completed=len(records),
                            duration_seconds=record.duration_seconds,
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
            import pandas as pd

            training = dataset.model_copy(
                update={"row_count": len(split.train.handle) + len(split.validation.handle)}
            ).with_handle(
                pd.concat([split.train.handle, split.validation.handle], ignore_index=True)
            )
            started = monotonic()
            pipeline, predictions, signature, test_score = run_in_worker(
                _assess,
                self.task,
                training,
                split.test,
                split.target,
                features,
                selected,
                spec.evaluation.metric,
                getattr(split, "classes", ()),
                getattr(split, "positive_label", None),
                worker_context,
                getattr(split, "time_column", None),
                budget=budget,
            )
            reference = _reference(pipeline, context.identity.run_id, "evaluated")
            prepared = TrainingResult(
                evaluated_model=reference,
                model=reference,
                assessment=Assessment(
                    model=reference,
                    metric=spec.evaluation.metric,
                    greater_is_better=METRIC_DIRECTIONS[spec.evaluation.metric],
                    validation_score=selected.validation_score,
                    test_score=test_score,
                    **(
                        {
                            "protocol": split.protocol,
                            "row_count": split.test.row_count,
                            "split_id": split.split_id,
                        }
                        if getattr(split, "folds", ())
                        else {}
                    ),
                ),
                candidates=records,
                resolved_search=domains,
                feature_signature=list(signature),
                evaluated_fit=_fit_data(training, getattr(split, "time_column", None)),
                predictions=predictions,
                pipeline=pipeline,
                assessment_fit_count=1,
                assessment_duration_seconds=monotonic() - started,
            )
            completed = publish_result(prepared, context)
            budget.check()
            if spec.refit_on_all_data:
                started = monotonic()
                payload, signature = run_in_worker(
                    _refit,
                    self.task,
                    dataset,
                    split.target,
                    features,
                    selected,
                    worker_context,
                    getattr(split, "time_column", None),
                    budget=budget,
                )
                if tuple(completed.feature_signature) != signature:
                    raise FrameworkError("DATA_INVALID", path="ml.refit.signature")
                reference = _reference(payload, context.identity.run_id, "refit")
                prepared = TrainingResult.model_validate(
                    {
                        **completed.model_dump(),
                        "predictions": completed.predictions,
                        "pipeline": payload,
                        "refit_model": reference,
                        "model": reference,
                        "refit_fit": _fit_data(dataset, getattr(split, "time_column", None)),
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


def _cutoff(dataset, time_column):
    return (
        dataset.handle[time_column].dt.tz_convert("UTC").max().to_pydatetime()
        if time_column
        else None
    )


def _fit_data(dataset, time_column=None):
    return FitData(
        dataset_ids=[dataset.id],
        row_count=len(dataset.handle),
        cutoff=_cutoff(dataset, time_column),
        source_versions={dataset.id: dataset.source_version}
        if dataset.source_version is not None
        else {},
    )


def _reference(payload, run_id, role):
    return ArtifactRef(
        uri=f"memory://{run_id}/{role}/{payload.checksum[7:]}",
        version=payload.checksum,
        kind="model",
        checksum=payload.checksum,
        producing_run_id=run_id,
    )


def _serialize(task, model, selected):
    if model.algorithm != selected.algorithm or model.parameters != selected.parameters:
        raise FrameworkError("DATA_INVALID", path="ml.model")
    content = pickle.dumps(model, protocol=5)
    variant = "classifier" if task == "classification" else "regressor"
    backend = "xgboost" if selected.algorithm.startswith("xgboost.") else "sklearn"
    dependencies = XGBOOST_DEPENDENCIES if backend == "xgboost" else SKLEARN_DEPENDENCIES
    return PipelinePayload(
        task=task,
        format=f"gmldf.{backend}.{variant}.pickle.v1",
        class_labels=list(model.classes) if task == "classification" else [],
        selected_trial_id=selected.trial_id,
        dependencies={**dependencies, **runtime_dependencies()},
        preprocessing=[model.preprocessing._configuration],
        checksum="sha256:" + hashlib.sha256(content).hexdigest(),
    ).with_content(content)


def _fit(
    task, training, target, features, algorithm, parameters, context, seed=None, time_column=None
):
    if algorithm.startswith("xgboost."):
        model = fit_xgboost(
            training,
            task=task,
            target=target,
            features=features,
            algorithm=algorithm,
            parameters=parameters,
            seed=seed,
            context=context,
        )
    else:
        fitter = fit_classifier if task == "classification" else fit_regressor
        model = fitter(
            training,
            target=target,
            features=features,
            algorithm=algorithm,
            parameters=parameters,
            context=context,
        )
    if time_column is not None:
        model = replace(
            model, fit_cutoff=_cutoff(training, time_column), fit_time_column=time_column
        )
    return model


def _score(task, actual, predicted, metric, classes, positive_label):
    if task == "classification":
        return classification_score(
            actual, predicted, metric=metric, classes=classes, positive_label=positive_label
        )
    return regression_score(actual, predicted, metric=metric)


def _trial_score(
    task,
    train,
    validation,
    target,
    features,
    algorithm,
    parameters,
    metric,
    classes,
    positive_label,
    context,
    seed,
):
    model = _fit(task, train, target, features, algorithm, parameters, context, seed)
    predicted = (
        model.predict_proba(validation)
        if task == "classification" and metric in {"roc_auc", "log_loss"}
        else model.predict(validation)
    )
    return _score(task, validation.handle[target], predicted, metric, classes, positive_label)


def _assess(
    task,
    training,
    test,
    target,
    features,
    selected,
    metric,
    classes,
    positive_label,
    context,
    time_column=None,
):
    import pandas as pd

    model = _fit(
        task,
        training,
        target,
        features,
        selected.algorithm,
        selected.parameters,
        context,
        selected.seed,
        time_column,
    )
    labels = model.predict(test)
    columns = []
    if task == "classification":
        probabilities = model.predict_proba(test)
        dtype = "string" if type(model.classes[0]) is str else "int64"
        frame = pd.DataFrame(
            {
                "prediction": pd.Series(labels, dtype="string" if dtype == "string" else "Int64"),
                **{f"probability_{i}": probabilities[:, i] for i in range(len(model.classes))},
            }
        )
        columns = [
            ColumnSpec(name=f"probability_{i}", dtype="float64", nullable=False)
            for i in range(len(model.classes))
        ]
        assessed = probabilities if metric in {"roc_auc", "log_loss"} else labels
    else:
        dtype = "float64"
        frame = pd.DataFrame({"prediction": labels})
        assessed = labels
    score = _score(task, test.handle[target], assessed, metric, classes, positive_label)
    predictions = DatasetRef(
        id="test_predictions",
        engine="pandas",
        materialization="memory",
        columns=[ColumnSpec(name="prediction", dtype=dtype, nullable=False), *columns],
        row_count=len(frame),
        source_version=test.source_version,
    ).with_handle(frame)
    return (
        _serialize(task, model, selected),
        predictions,
        model.preprocessing.input_signature,
        score,
    )


def _refit(task, dataset, target, features, selected, context, time_column=None):
    model = _fit(
        task,
        dataset,
        target,
        features,
        selected.algorithm,
        selected.parameters,
        context,
        selected.seed,
        time_column,
    )
    return _serialize(task, model, selected), model.preprocessing.input_signature


def _cv_trial_score(
    task,
    folds,
    target,
    features,
    algorithm,
    parameters,
    metric,
    classes,
    positive_label,
    context,
    seed,
    time_column,
):
    import math

    completed, fits = [], 0
    for fold in folds:
        train, validation = fold.train, fold.validation
        try:
            model = _fit(
                task, train, target, features, algorithm, parameters, context, seed, time_column
            )
            fits += 1
            predicted = (
                model.predict_proba(validation)
                if task == "classification" and metric in {"roc_auc", "log_loss"}
                else model.predict(validation)
            )
            score = _score(
                task, validation.handle[target], predicted, metric, classes, positive_label
            )
        except FrameworkError as cause:
            if cause.error.path == "ml.fit":
                fits += 1
            return None, completed, fits, cause.error
        completed.append(
            FoldScore(
                fold_id=fold.id,
                split_id=fold.split_id,
                score=score,
                train_rows=train.row_count,
                validation_rows=validation.row_count,
                train_cutoff=fold.train_cutoff,
                validation_start=fold.validation_start,
                validation_end=fold.validation_end,
            )
        )
    score = math.fsum(f.score for f in completed) / len(completed)
    return score, completed, fits, None
