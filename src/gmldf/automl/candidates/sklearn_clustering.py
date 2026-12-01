"""Explicit KMeans with fold-fitted features and row-identity-preserving assignments."""

import warnings
from dataclasses import dataclass, field
from typing import Annotated

from pydantic import Field, ValidationError

from gmldf.automl.clustering import row_identity
from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext
from gmldf.processing.preprocessing import (
    SKLEARN_DEPENDENCIES,
    FeatureSpec,
    FittedPreprocessor,
    fit_preprocessor,
)


class KMeansParams(Spec):
    n_clusters: Annotated[int, Field(ge=2, le=1024)] = 2
    n_init: Annotated[int, Field(ge=1, le=128)] = 10
    max_iter: Annotated[int, Field(ge=1, le=10000)] = 300
    tol: Annotated[float, Field(gt=0)] = 0.0001


CAPABILITIES = (
    Capability(
        id="pandas_kmeans",
        operation="fit",
        engine="pandas",
        profile="local",
        task="clustering",
        algorithm="sklearn.kmeans",
        status="verified",
        dependencies=SKLEARN_DEPENDENCIES,
        install_extra="sklearn",
    ),
)


@dataclass(frozen=True)
class KMeansModel:
    parameters: dict
    preprocessing: FittedPreprocessor
    input_signature: tuple[ColumnSpec, ...]
    row_id_column: str
    fit_rows: int
    seed: int | None
    _estimator: object = field(repr=False)
    algorithm: str = "sklearn.kmeans"

    def predict(self, dataset: DatasetRef):
        import numpy as np

        row_identity(dataset, self.row_id_column)
        try:
            needed = {column.name for column in self.input_signature}
            if [(c.name, c.dtype) for c in dataset.columns if c.name in needed] != [
                (c.name, c.dtype) for c in self.input_signature
            ]:
                raise ValueError("matching_input_signature_required")
            labels = self._estimator.predict(self.preprocessing.transform(dataset))
            if (
                labels.shape != (len(dataset.handle),)
                or labels.dtype.kind not in {"i", "u"}
                or (labels < 0).any()
                or (labels >= self.parameters["n_clusters"]).any()
                or not np.isfinite(labels).all()
            ):
                raise ValueError("matching_integer_assignments_required")
            return labels
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="model.predict") from cause

    def assignments(self, dataset: DatasetRef) -> DatasetRef:
        import pandas as pd

        labels = self.predict(dataset)
        identity = row_identity(dataset, self.row_id_column)
        frame = pd.DataFrame(
            {
                self.row_id_column: dataset.handle[self.row_id_column]
                .reset_index(drop=True)
                .copy(deep=True),
                "cluster": pd.Series(labels, dtype="Int64"),
            }
        )
        return DatasetRef(
            id="assignments",
            engine="pandas",
            materialization="memory",
            columns=[identity, ColumnSpec(name="cluster", dtype="int64", nullable=False)],
            row_count=len(frame),
            source_uri=dataset.source_uri,
            source_version=dataset.source_version,
        ).with_handle(frame)


def fit_kmeans(
    training: DatasetRef,
    *,
    features: FeatureSpec,
    row_id_column: str,
    parameters: dict,
    seed: int | None,
    context: RunContext,
) -> KMeansModel:
    CapabilityRegistry(CAPABILITIES).require(
        CapabilityRequest(
            operation="fit",
            engine="pandas",
            profile="local",
            task="clustering",
            algorithm="sklearn.kmeans",
        ),
        allowed=context.allowed_capabilities,
        path="ml.algorithms",
    )
    try:
        parameters = KMeansParams.model_validate(parameters).model_dump(mode="json")
    except (ValidationError, TypeError) as cause:
        raise ConfigError("ml.algorithms.parameters", "invalid_kmeans_parameters") from cause
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ConfigError("ml.tuning.seed", "supported_random_seed_required")
    if row_id_column in features.features or row_id_column == "cluster":
        raise ConfigError("ml.features", "row_identity_cannot_be_learned")
    identity = row_identity(training, row_id_column)
    if len(training.handle) < parameters["n_clusters"]:
        raise FrameworkError("EXECUTION_FAILED", path="ml.cluster_count")
    preprocessing = fit_preprocessor(training, features, context)
    matrix = preprocessing.transform(training)
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.exceptions import ConvergenceWarning

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator = KMeans(algorithm="lloyd", random_state=seed, **parameters).fit(matrix)
        if (
            not np.isfinite(estimator.cluster_centers_).all()
            or np.unique(estimator.labels_).size != parameters["n_clusters"]
        ):
            raise ValueError("nondegenerate_finite_fitted_centers_required")
        needed = {row_id_column, *features.features}
        signature = tuple(
            identity if column.name == row_id_column else column
            for column in training.columns
            if column.name in needed
        )
        return KMeansModel(
            parameters,
            preprocessing,
            signature,
            row_id_column,
            len(training.handle),
            seed,
            estimator,
        )
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.fit") from cause
