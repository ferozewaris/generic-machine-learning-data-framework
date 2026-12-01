"""Trusted, compatible native forecast loading; no fitting or AutoML orchestration."""

from gmldf.automl.candidates.profiles import ARIMA, NAIVE_LAST, runtime_dependencies
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ArtifactRef, ColumnSpec, RunContext, TrainingResult
from gmldf.model_lifecycle.local import read_bundle


def load_native(reference: ArtifactRef, context: RunContext) -> tuple[object, TrainingResult]:
    manifest = read_bundle(reference, context)
    result = manifest.training_result
    pipeline = result.pipeline
    if (
        pipeline.task == "classification"
        and pipeline.format == "gmldf.sklearn.classifier.pickle.v1"
    ):
        from gmldf.model_lifecycle.classifiers import load_classifier

        return load_classifier(result, reference, context)
    if pipeline.task == "regression" and pipeline.format == "gmldf.sklearn.regressor.pickle.v1":
        from gmldf.model_lifecycle.regressors import load_regressor

        return load_regressor(result, reference, context)
    if pipeline.task == "clustering" and pipeline.format == "gmldf.sklearn.kmeans.pickle.v1":
        from gmldf.model_lifecycle.clusters import load_cluster

        return load_cluster(result, reference, context)
    xgboost_formats = {
        "classification": "gmldf.xgboost.classifier.pickle.v1",
        "regression": "gmldf.xgboost.regressor.pickle.v1",
    }
    if pipeline.format == xgboost_formats.get(pipeline.task):
        from gmldf.model_lifecycle.xgboost import load_xgboost

        return load_xgboost(result, reference, context)
    if pipeline.task == "forecasting" and pipeline.format == "gmldf.prophet.json.v1":
        from gmldf.model_lifecycle.prophet import load_prophet

        return load_prophet(result, reference, context)
    profiles = {
        "gmldf.naive.last.json.v1": NAIVE_LAST,
        "gmldf.statsmodels.arima.pickle.v1": ARIMA,
    }
    if pipeline.format not in profiles or pipeline.task != "forecasting" or pipeline.preprocessing:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.pipeline")
    profile = profiles[pipeline.format]
    selected = next(
        record for record in result.candidates if record.trial_id == pipeline.selected_trial_id
    )
    fit = result.refit_fit if result.refit_model is not None else result.evaluated_fit
    if (
        selected.algorithm != profile.algorithm
        or fit.cutoff is None
        or fit.row_count <= 0
        or len(result.feature_signature) != 1
        or result.feature_signature[0].dtype != "timestamp"
        or result.feature_signature[0].nullable
        or result.predictions.engine != "pandas"
        or result.predictions.columns
        != [
            ColumnSpec(name="timestamp", dtype="timestamp", nullable=False),
            ColumnSpec(name="prediction", dtype="float64", nullable=False),
        ]
    ):
        raise FrameworkError("DATA_INVALID", path="model.signature")
    declaration = profile.model_copy(
        update={
            "operation": "load",
            "id": "local_pickle_load" if profile == ARIMA else "local_model_bundle_load",
        }
    )
    CapabilityRegistry([declaration]).require(
        CapabilityRequest(
            operation="load",
            engine="pandas",
            profile="local",
            task="forecasting",
            algorithm=profile.algorithm,
        ),
        allowed=context.allowed_capabilities,
        path="model.pipeline",
    )
    if pipeline.dependencies != {**profile.dependencies, **runtime_dependencies()}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.dependencies")
    try:
        if profile == NAIVE_LAST:
            from gmldf.automl.candidates.naive import NaiveModel

            native = NaiveModel.model_validate_json(pipeline.content)
            if selected.parameters:
                raise ValueError("naive_parameters_must_be_empty")
        else:
            import pickle

            import pandas as pd
            from statsmodels.tsa.arima.model import ARIMAResultsWrapper

            from gmldf.automl.candidates.arima import ArimaModel, ArimaParams

            parameters = ArimaParams.model_validate(selected.parameters)
            if parameters.model_dump(mode="json") != selected.parameters:
                raise ValueError("resolved_arima_parameters_required")
            native = pickle.loads(pipeline.content)
            if type(native) is not ArimaModel or type(native.results) is not ARIMAResultsWrapper:
                raise ValueError("native_arima_model_required")
            validated = ArimaModel.model_validate_json(native.model_dump_json())
            if (
                validated.parameters != parameters
                or native.results.nobs != fit.row_count
                or native.results.model.order != parameters.order
                or native.results.model.trend != parameters.trend
                or native.results.model.enforce_stationarity != parameters.enforce_stationarity
                or native.results.model.enforce_invertibility != parameters.enforce_invertibility
                or native.results.mle_settings.get("maxiter") != parameters.maxiter
                or native.results.mle_retvals.get("converged") is not True
                or not pd.date_range(
                    end=validated.cutoff, periods=fit.row_count, freq=validated.frequency
                ).equals(native.results.model.data.row_labels.tz_convert("UTC"))
            ):
                raise ValueError("native_fit_identity_mismatch")
            validated._results = native.results
            native = validated
        if native.cutoff != fit.cutoff or native.time_column != result.feature_signature[0].name:
            raise ValueError("native_feature_origin_mismatch")
        return native, result.with_model_reference(reference)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause
