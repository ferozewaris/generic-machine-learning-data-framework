"""Trusted fitted-regressor loading and finite batch prediction; no fitting."""

from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.sklearn_regression import CAPABILITIES, PARAMETERS, RegressorModel
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, PredictionResult
from gmldf.model_lifecycle.predictor import Predictor, validate_fit_cutoff
from gmldf.processing.preprocessing import SKLEARN_DEPENDENCIES, FeatureSpec, FittedPreprocessor


def load_regressor(result, reference, context):
    pipeline = result.pipeline
    selected = next(
        record for record in result.candidates if record.trial_id == pipeline.selected_trial_id
    )
    profile = next(
        (profile for profile in CAPABILITIES if profile.algorithm == selected.algorithm), None
    )
    if profile is None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.pipeline")
    declaration = profile.model_copy(update={"operation": "load", "id": "local_pickle_load"})
    CapabilityRegistry([declaration]).require(
        CapabilityRequest(
            operation="load",
            engine="pandas",
            profile="local",
            task="regression",
            algorithm=profile.algorithm,
        ),
        allowed=context.allowed_capabilities,
        path="model.pipeline",
    )
    if pipeline.dependencies != {**SKLEARN_DEPENDENCIES, **runtime_dependencies()}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.dependencies")
    fit = result.refit_fit if result.refit_model is not None else result.evaluated_fit
    try:
        import pickle

        import numpy as np
        from sklearn.compose import ColumnTransformer
        from sklearn.dummy import DummyRegressor
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline

        if (
            fit.row_count <= 0
            or not result.feature_signature
            or len(pipeline.preprocessing) != 1
            or pipeline.class_labels
            or result.predictions.engine != "pandas"
            or result.predictions.columns
            != [ColumnSpec(name="prediction", dtype="float64", nullable=False)]
        ):
            raise ValueError("complete_regression_signature_required")
        parameters = (
            PARAMETERS[selected.algorithm]
            .model_validate(selected.parameters)
            .model_dump(mode="json")
        )
        native = pickle.loads(pipeline.content)
        expected = DummyRegressor if selected.algorithm == "sklearn.dummy_regressor" else Ridge
        if (
            type(native) is not RegressorModel
            or type(native._estimator) is not expected
            or type(native.preprocessing) is not FittedPreprocessor
        ):
            raise ValueError("native_fitted_regressor_required")
        validate_fit_cutoff(native, fit)
        preprocessing = native.preprocessing
        features = FeatureSpec.model_validate_json(preprocessing._configuration)
        if (
            native.algorithm != selected.algorithm
            or native.parameters != parameters
            or parameters != selected.parameters
            or native.fit_rows != fit.row_count
            or tuple(result.feature_signature) != preprocessing.input_signature
            or pipeline.preprocessing != [preprocessing._configuration]
            or features.features != [column.name for column in result.feature_signature]
        ):
            raise ValueError("native_fit_identity_mismatch")
        transformer = preprocessing._pipeline
        if (
            type(transformer) is not Pipeline
            or type(transformer.named_steps.get("columns")) is not ColumnTransformer
            or transformer.n_features_in_ != len(features.features)
            or transformer.get_feature_names_out().tolist()
            != [column.name for column in preprocessing.feature_signature]
            or native._estimator.n_features_in_ != len(preprocessing.feature_signature)
        ):
            raise ValueError("matching_fitted_feature_pipeline_required")
        actual = native._estimator.get_params(deep=False)
        if expected is DummyRegressor:
            if (
                actual["strategy"] != "mean"
                or native._estimator.constant_.shape != (1, 1)
                or not np.isfinite(native._estimator.constant_).all()
            ):
                raise ValueError("valid_fitted_mean_required")
        elif (
            actual["solver"] != "lsqr"
            or any(actual[name] != value for name, value in parameters.items())
            or native._estimator.coef_.shape != (len(preprocessing.feature_signature),)
            or not np.isfinite(native._estimator.coef_).all()
            or not np.isfinite(native._estimator.intercept_)
        ):
            raise ValueError("matching_fitted_regressor_required")
        return native, result.with_model_reference(reference)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause


class RegressorPredictor(Predictor):
    def predict(self, dataset: DatasetRef) -> PredictionResult:
        import pandas as pd

        try:
            verified = self.validate_features(dataset)
            if tuple(dataset.columns) != self.feature_signature or verified.handle.empty:
                raise ValueError("exact_nonempty_feature_signature_required")
            values = self._native.predict(verified)
            predictions = pd.DataFrame({"prediction": values})
            reference = DatasetRef(
                id="predictions",
                engine="pandas",
                materialization="memory",
                columns=[ColumnSpec(name="prediction", dtype="float64", nullable=False)],
                row_count=len(values),
                source_uri=verified.source_uri,
                source_version=verified.source_version,
            ).with_handle(predictions)
            return PredictionResult(model=self.model, predictions=reference)
        except FrameworkError:
            raise
        except MemoryError as cause:
            raise FrameworkError("RESOURCE_LIMIT", path="model.predict") from cause
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause
