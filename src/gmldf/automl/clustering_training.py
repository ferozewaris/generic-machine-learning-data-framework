"""Bounded clustering selection on a named holdout; no supervised test-score claim."""

import hashlib
import pickle
from itertools import product
from math import prod
from time import monotonic

from gmldf.automl.base import TrainingFailure, publish_result
from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.sklearn_clustering import CAPABILITIES, fit_kmeans
from gmldf.automl.clustering import (
    clustering_features,
    clustering_score,
    split_clustering_data,
    validate_clustering_spec,
)
from gmldf.automl.default_spaces import resolve_search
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
    FitData,
    PipelinePayload,
    TrainingResult,
)
from gmldf.processing.preprocessing import PREPROCESS, SKLEARN_DEPENDENCIES


class ClusteringTrainer:
    capabilities = (*CAPABILITIES, PREPROCESS)

    def _prepare(self, spec, context):
        try:
            spec = MLSpec.model_validate(spec.model_dump())
        except (ValueError, AttributeError) as cause:
            raise ConfigError("ml", "valid_ml_spec_required") from cause
        budget = TrainingBudget(context, spec.tuning.timeout_seconds)
        budget.check()
        validate_clustering_spec(spec)
        features = clustering_features(spec)
        if spec.tuning.seed is not None and not 0 <= spec.tuning.seed < 2**32:
            raise ConfigError("ml.tuning.seed", "supported_random_seed_required")
        if features.categorical and spec.evaluation.metric in {
            "calinski_harabasz",
            "davies_bouldin",
        }:
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.evaluation.metric")
        domains = resolve_search(spec)
        registry = CapabilityRegistry(self.capabilities)
        for operation, task, algorithm in [
            ("fit", "clustering", "sklearn.kmeans"),
            ("preprocess", None, None),
        ]:
            registry.require(
                CapabilityRequest(
                    operation=operation,
                    engine="pandas",
                    profile="local",
                    task=task,
                    algorithm=algorithm,
                ),
                allowed=context.allowed_capabilities,
                path="ml.algorithms" if operation == "fit" else "ml.preprocessing",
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
            split = split_clustering_data(dataset, spec)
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
                sum(prod(len(values) for values in domain.domain.values()) for domain in domains),
            )
            winner, model = None, None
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
                        candidate, score = run_in_worker(
                            _evaluate,
                            split.train,
                            split.assessment,
                            features,
                            split.row_id_column,
                            parameters,
                            spec.tuning.seed,
                            spec.evaluation.metric,
                            split.label_column,
                            worker_context,
                            budget=budget,
                        )
                    except FrameworkError as cause:
                        fit_count = (
                            0
                            if cause.error.path == "ml.cluster_count"
                            else 1
                            if cause.error.path in {"ml.fit", "ml.assessment.clusters"}
                            else None
                        )
                        record = CandidateRecord(
                            trial_id=trial_id,
                            algorithm=domain.algorithm,
                            defaults_version=domain.defaults_version,
                            parameters=parameters,
                            status="failed",
                            error=cause.error,
                            seed=spec.tuning.seed,
                            fit_count=fit_count,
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
                        if cause.error.code != "EXECUTION_FAILED" or cause.error.path not in {
                            "ml.fit",
                            "ml.cluster_count",
                            "ml.assessment.clusters",
                        }:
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
                            fit_count=1,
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
                        if (
                            winner is None
                            or select_winner(
                                [winner, record],
                                greater_is_better=METRIC_DIRECTIONS[spec.evaluation.metric],
                            )
                            is record
                        ):
                            winner, model = record, candidate
                if len(records) >= spec.tuning.max_trials:
                    break
            budget.check()
            if winner is None:
                raise FrameworkError("EXECUTION_FAILED", path="ml.algorithms")
            started = monotonic()
            pipeline, predictions = run_in_worker(
                _materialize, model, dataset, winner, budget=budget
            )
            reference = _reference(pipeline, context.identity.run_id, "evaluated")
            prepared = TrainingResult(
                evaluated_model=reference,
                model=reference,
                assessment=Assessment(
                    model=reference,
                    metric=spec.evaluation.metric,
                    greater_is_better=METRIC_DIRECTIONS[spec.evaluation.metric],
                    validation_score=winner.validation_score,
                    protocol=split.protocol,
                    row_count=split.assessment.row_count,
                    split_id=split.split_id,
                ),
                candidates=records,
                resolved_search=domains,
                feature_signature=list(model.input_signature),
                evaluated_fit=_fit_data(split.train),
                predictions=predictions,
                pipeline=pipeline,
                assessment_fit_count=0,
                assessment_duration_seconds=monotonic() - started,
            )
            completed = publish_result(prepared, context)
            budget.check()
            if spec.refit_on_all_data:
                started = monotonic()
                pipeline, signature = run_in_worker(
                    _refit,
                    dataset,
                    features,
                    split.row_id_column,
                    winner,
                    spec.tuning.seed,
                    worker_context,
                    budget=budget,
                )
                if tuple(completed.feature_signature) != signature:
                    raise FrameworkError("DATA_INVALID", path="ml.refit.signature")
                reference = _reference(pipeline, context.identity.run_id, "refit")
                prepared = TrainingResult.model_validate(
                    {
                        **completed.model_dump(),
                        "predictions": completed.predictions,
                        "pipeline": pipeline,
                        "refit_model": reference,
                        "model": reference,
                        "refit_fit": _fit_data(dataset),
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


def _fit_data(dataset):
    return FitData(
        dataset_ids=[dataset.id],
        row_count=len(dataset.handle),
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


def _evaluate(train, assessment, features, row_id, parameters, seed, metric, label_column, context):
    import numpy as np

    model = fit_kmeans(
        train,
        features=features,
        row_id_column=row_id,
        parameters=parameters,
        seed=seed,
        context=context,
    )
    assignments = model.predict(assessment)
    if not 2 <= np.unique(assignments).size < len(assignments):
        raise FrameworkError("EXECUTION_FAILED", path="ml.assessment.clusters")
    matrix = model.preprocessing.transform(assessment)
    labels = assessment.handle[label_column] if label_column is not None else None
    return model, clustering_score(matrix, assignments, metric=metric, external_labels=labels)


def _serialize(model, selected):
    if (
        model.algorithm != selected.algorithm
        or model.parameters != selected.parameters
        or model.seed != selected.seed
    ):
        raise FrameworkError("DATA_INVALID", path="ml.model")
    content = pickle.dumps(model, protocol=5)
    return PipelinePayload(
        task="clustering",
        format="gmldf.sklearn.kmeans.pickle.v1",
        selected_trial_id=selected.trial_id,
        dependencies={**SKLEARN_DEPENDENCIES, **runtime_dependencies()},
        preprocessing=[model.preprocessing._configuration],
        checksum="sha256:" + hashlib.sha256(content).hexdigest(),
    ).with_content(content)


def _materialize(model, dataset, selected):
    return _serialize(model, selected), model.assignments(dataset)


def _refit(dataset, features, row_id, selected, seed, context):
    model = fit_kmeans(
        dataset,
        features=features,
        row_id_column=row_id,
        parameters=selected.parameters,
        seed=seed,
        context=context,
    )
    return _serialize(model, selected), model.input_signature
