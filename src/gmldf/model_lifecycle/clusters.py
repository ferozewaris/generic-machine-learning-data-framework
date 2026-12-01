"""Trusted native KMeans loading and identity-preserving no-fit inference."""

from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.sklearn_clustering import CAPABILITIES, KMeansModel, KMeansParams
from gmldf.automl.clustering import INTERNAL_METRICS
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.config import METRIC_DIRECTIONS
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, PredictionResult
from gmldf.model_lifecycle.predictor import Predictor
from gmldf.processing.preprocessing import SKLEARN_DEPENDENCIES, FeatureSpec, FittedPreprocessor


def load_cluster(result, reference, context):
    pipeline = result.pipeline
    selected = next(
        record for record in result.candidates if record.trial_id == pipeline.selected_trial_id
    )
    if selected.algorithm != "sklearn.kmeans":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.pipeline")
    declaration = CAPABILITIES[0].model_copy(
        update={"operation": "load", "id": "local_pickle_load"}
    )
    CapabilityRegistry([declaration]).require(
        CapabilityRequest(
            operation="load",
            engine="pandas",
            profile="local",
            task="clustering",
            algorithm="sklearn.kmeans",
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
        from sklearn.cluster import KMeans
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline

        assessment = result.assessment
        if (
            fit.row_count < 2
            or fit.cutoff is not None
            or pipeline.class_labels
            or len(pipeline.preprocessing) != 1
            or assessment.protocol not in {"holdout_internal", "holdout_external"}
            or assessment.row_count is None
            or assessment.row_count < 3
            or assessment.split_id is None
            or assessment.test_score is not None
            or result.evaluated_fit.row_count + assessment.row_count != result.predictions.row_count
        ):
            raise ValueError("complete_clustering_population_required")
        if (
            (
                assessment.protocol == "holdout_internal"
                and assessment.metric not in INTERNAL_METRICS
            )
            or (
                assessment.protocol == "holdout_external"
                and assessment.metric != "adjusted_rand_score"
            )
            or assessment.greater_is_better != METRIC_DIRECTIONS[assessment.metric]
        ):
            raise ValueError("matching_assessment_protocol_required")
        parameters = KMeansParams.model_validate(selected.parameters).model_dump(mode="json")
        native = pickle.loads(pipeline.content)
        if (
            type(native) is not KMeansModel
            or type(native._estimator) is not KMeans
            or type(native.preprocessing) is not FittedPreprocessor
        ):
            raise ValueError("native_fitted_kmeans_required")
        preprocessing = native.preprocessing
        features = FeatureSpec.model_validate_json(preprocessing._configuration)
        if (
            native.algorithm != selected.algorithm
            or native.parameters != parameters
            or parameters != selected.parameters
            or native.fit_rows != fit.row_count
            or native.seed != selected.seed
            or type(native.seed) is not type(selected.seed)
            or tuple(result.feature_signature) != native.input_signature
            or pipeline.preprocessing != [preprocessing._configuration]
        ):
            raise ValueError("native_fit_identity_mismatch")
        columns = {column.name: column for column in native.input_signature}
        identity = columns[native.row_id_column]
        if (
            identity.dtype not in {"string", "int64"}
            or identity.nullable
            or identity.name == "cluster"
            or identity.name in features.features
            or len(columns) != len(features.features) + 1
            or len(native.input_signature) != len(columns)
            or set(columns) != {identity.name, *features.features}
            or tuple(columns[name] for name in features.features) != preprocessing.input_signature
        ):
            raise ValueError("matching_identity_and_feature_signature_required")
        transformer = preprocessing._pipeline
        width = len(preprocessing.feature_signature)
        if (
            type(transformer) is not Pipeline
            or type(transformer.named_steps.get("columns")) is not ColumnTransformer
            or transformer.n_features_in_ != len(features.features)
            or transformer.get_feature_names_out().tolist()
            != [c.name for c in preprocessing.feature_signature]
            or native._estimator.n_features_in_ != width
        ):
            raise ValueError("matching_fitted_preprocessing_required")
        actual = native._estimator.get_params(deep=False)
        labels = native._estimator.labels_
        if (
            actual["algorithm"] != "lloyd"
            or actual["random_state"] != native.seed
            or any(actual[name] != value for name, value in parameters.items())
            or native._estimator.cluster_centers_.shape != (parameters["n_clusters"], width)
            or not np.isfinite(native._estimator.cluster_centers_).all()
            or labels.shape != (fit.row_count,)
            or labels.dtype.kind not in {"i", "u"}
            or (labels < 0).any()
            or (labels >= parameters["n_clusters"]).any()
            or np.unique(labels).size != parameters["n_clusters"]
            or not 1 <= native._estimator.n_iter_ <= parameters["max_iter"]
        ):
            raise ValueError("matching_fitted_cluster_state_required")
        if result.predictions.engine != "pandas" or result.predictions.columns != [
            identity,
            ColumnSpec(name="cluster", dtype="int64", nullable=False),
        ]:
            raise ValueError("matching_assignment_signature_required")
        return native, result.with_model_reference(reference)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause


class ClusterPredictor(Predictor):
    def predict(self, dataset: DatasetRef) -> PredictionResult:
        try:
            verified = self.validate_features(dataset)
            if tuple(dataset.columns) != self.feature_signature or verified.handle.empty:
                raise ValueError("exact_nonempty_feature_signature_required")
            return PredictionResult(
                model=self.model, predictions=self._native.assignments(verified)
            )
        except FrameworkError:
            raise
        except MemoryError as cause:
            raise FrameworkError("RESOURCE_LIMIT", path="model.predict") from cause
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause
