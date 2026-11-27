"""Trusted fitted-classifier loading and batch prediction; never fitting."""

from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.sklearn_classification import CAPABILITIES, PARAMETERS, ClassifierModel
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, PredictionResult
from gmldf.model_lifecycle.predictor import Predictor, validate_fit_cutoff
from gmldf.processing.preprocessing import SKLEARN_DEPENDENCIES, FeatureSpec, FittedPreprocessor


def load_classifier(result, reference, context):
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
            task="classification",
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
        from sklearn.dummy import DummyClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline

        if (
            fit.row_count <= 0
            or not result.feature_signature
            or result.predictions.engine != "pandas"
            or len(pipeline.preprocessing) != 1
        ):
            raise ValueError("complete_classification_signature_required")
        parameters = (
            PARAMETERS[selected.algorithm]
            .model_validate(selected.parameters)
            .model_dump(mode="json")
        )
        native = pickle.loads(pipeline.content)
        expected = (
            DummyClassifier
            if selected.algorithm == "sklearn.dummy_classifier"
            else LogisticRegression
        )
        if (
            type(native) is not ClassifierModel
            or type(native._estimator) is not expected
            or type(native.preprocessing) is not FittedPreprocessor
        ):
            raise ValueError("native_fitted_classifier_required")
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
        if (
            tuple(pipeline.class_labels) != native.classes
            or len(native.classes) < 2
            or type(native.classes[0]) not in {str, int}
            or any(type(value) is not type(native.classes[0]) for value in native.classes)
            or tuple(sorted(set(native.classes))) != native.classes
            or tuple(native._estimator.classes_.tolist()) != native.classes
        ):
            raise ValueError("matching_fitted_class_order_required")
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
        if expected is DummyClassifier:
            if (
                actual["strategy"] != "prior"
                or native._estimator.class_prior_.shape != (len(native.classes),)
                or not np.isfinite(native._estimator.class_prior_).all()
                or not np.isclose(native._estimator.class_prior_.sum(), 1.0)
            ):
                raise ValueError("valid_fitted_prior_required")
        elif (
            actual["solver"] != "lbfgs"
            or any(actual[name] != value for name, value in parameters.items())
            or not np.isfinite(native._estimator.coef_).all()
            or not np.isfinite(native._estimator.intercept_).all()
        ):
            raise ValueError("matching_fitted_estimator_required")
        dtype = "string" if type(native.classes[0]) is str else "int64"
        columns = [
            ColumnSpec(name="prediction", dtype=dtype, nullable=False),
            *[
                ColumnSpec(name=f"probability_{index}", dtype="float64", nullable=False)
                for index in range(len(native.classes))
            ],
        ]
        if result.predictions.columns != columns:
            raise ValueError("matching_prediction_signature_required")
        return native, result.with_model_reference(reference)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause


class ClassifierPredictor(Predictor):
    @property
    def classes(self):
        return self._native.classes

    def predict(self, dataset: DatasetRef) -> PredictionResult:
        import pandas as pd

        try:
            metadata = DatasetRef.model_validate_json(dataset.model_dump_json(warnings=False))
            frame = dataset.handle
            if metadata.engine != "pandas":
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
            if (
                metadata.materialization != "memory"
                or tuple(metadata.columns) != self.feature_signature
                or not isinstance(frame, pd.DataFrame)
                or frame.empty
                or frame.columns.tolist() != [c.name for c in self.feature_signature]
                or metadata.row_count is not None
                and metadata.row_count != len(frame)
            ):
                raise ValueError("exact_feature_signature_required")
            labels, probabilities = (
                self._native.predict(dataset),
                self._native.predict_proba(dataset),
            )
            dtype = "string" if type(self._native.classes[0]) is str else "int64"
            predictions = pd.DataFrame(
                {
                    "prediction": pd.Series(
                        labels, dtype="string" if dtype == "string" else "Int64"
                    ),
                    **{
                        f"probability_{i}": probabilities[:, i]
                        for i in range(len(self._native.classes))
                    },
                }
            )
            reference = DatasetRef(
                id="predictions",
                engine="pandas",
                materialization="memory",
                columns=[
                    ColumnSpec(name="prediction", dtype=dtype, nullable=False),
                    *[
                        ColumnSpec(name=f"probability_{i}", dtype="float64", nullable=False)
                        for i in range(len(self._native.classes))
                    ],
                ],
                row_count=len(predictions),
                source_uri=metadata.source_uri,
                source_version=metadata.source_version,
            ).with_handle(predictions)
            return PredictionResult(model=self.model, predictions=reference)
        except FrameworkError:
            raise
        except MemoryError as cause:
            raise FrameworkError("RESOURCE_LIMIT", path="model.predict") from cause
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause
