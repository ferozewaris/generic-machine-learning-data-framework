"""Explicit fold-fitted sklearn preprocessing; inference exposes transform only."""

import math
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import Field, model_validator

from gmldf.core.capabilities import Capability, CapabilityRegistry, CapabilityRequest
from gmldf.core.config import ConfigError, Spec, Text
from gmldf.core.errors import FrameworkError
from gmldf.core.runtime_profiles import PANDAS_LOCAL
from gmldf.core.types import ColumnSpec, DatasetRef, RunContext

SKLEARN_DEPENDENCIES = {
    **PANDAS_LOCAL,
    "scikit-learn": "1.9.1",
    "scipy": "1.17.1",
    "joblib": "1.6.0",
    "cloudpickle": "3.1.3",
    "threadpoolctl": "3.8.0",
    "narwhals": "2.28.0",
}
PREPROCESS = Capability(
    id="pandas_sklearn_preprocess",
    operation="preprocess",
    engine="pandas",
    profile="local",
    status="verified",
    dependencies=SKLEARN_DEPENDENCIES,
    install_extra="sklearn",
)


class FeatureSpec(Spec):
    features: Annotated[list[Text], Field(min_length=1)]
    numeric: list[Text] = Field(default_factory=list)
    categorical: list[Text] = Field(default_factory=list)
    numeric_imputation: Literal["none", "mean", "median"] = "none"
    categorical_imputation: Literal["none", "most_frequent"] = "none"
    scaler: Literal["none", "standard"] = "none"
    unknown_categories: Literal["error", "ignore"] = "error"
    selector: Literal["none", "variance"] = "none"

    @model_validator(mode="after")
    def roles(self):
        roles = [*self.numeric, *self.categorical]
        if (
            len(set(self.features)) != len(self.features)
            or len(roles) != len(set(roles))
            or set(roles) != set(self.features)
        ):
            raise ValueError("explicit_disjoint_complete_roles_required")
        if (self.scaler != "none" or self.numeric_imputation != "none") and not self.numeric:
            raise ValueError("numeric_features_required")
        if self.categorical_imputation != "none" and not self.categorical:
            raise ValueError("categorical_features_required")
        return self


def _frame(dataset, spec, signature=None):
    import numpy as np
    import pandas as pd

    if dataset.engine != "pandas":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="dataset.engine")
    frame = dataset.handle
    columns = {column.name: column for column in dataset.columns}
    if not isinstance(frame, pd.DataFrame) or list(frame.columns) != list(columns):
        raise ValueError("matching_dataframe_schema_required")
    selected = tuple(columns[name] for name in spec.features)
    if signature is not None and [(c.name, c.dtype) for c in selected] != [
        (c.name, c.dtype) for c in signature
    ]:
        raise ValueError("matching_feature_signature_required")
    frame = frame.loc[:, spec.features].copy()
    for name in spec.numeric:
        values = frame[name]
        if (
            columns[name].dtype not in {"int64", "float64"}
            or not (
                pd.api.types.is_integer_dtype(values.dtype)
                or pd.api.types.is_float_dtype(values.dtype)
            )
            or (columns[name].dtype == "int64" and not pd.api.types.is_integer_dtype(values.dtype))
            or not values.dropna().map(math.isfinite).all()
        ):
            raise ValueError("finite_numeric_features_required")
        frame[name] = values.astype("float64")
        if spec.numeric_imputation == "none" and values.isna().any():
            raise ValueError("explicit_numeric_imputation_required")
    for name in spec.categorical:
        values = frame[name]
        if (
            columns[name].dtype != "string"
            or not values.dropna().map(lambda value: isinstance(value, str)).all()
        ):
            raise ValueError("string_categories_required")
        frame[name] = values.astype(object).where(values.notna(), np.nan)
        if spec.categorical_imputation == "none" and values.isna().any():
            raise ValueError("explicit_categorical_imputation_required")
    return frame, selected


@dataclass(frozen=True)
class FittedPreprocessor:
    input_signature: tuple[ColumnSpec, ...]
    feature_signature: tuple[ColumnSpec, ...]
    _configuration: str = field(repr=False)
    _pipeline: object = field(repr=False, compare=False)

    def transform(self, dataset: DatasetRef):
        import numpy as np
        from scipy.sparse import issparse

        try:
            spec = FeatureSpec.model_validate_json(self._configuration)
            frame, _ = _frame(dataset, spec, self.input_signature)
            if frame.empty:
                return np.empty((0, len(self.feature_signature)), dtype="float64")
            matrix = self._pipeline.transform(frame)
            names = self._pipeline.get_feature_names_out().tolist()
            if (
                names != [column.name for column in self.feature_signature]
                or not np.isfinite(matrix.data if issparse(matrix) else matrix).all()
            ):
                raise ValueError("finite_matching_feature_output_required")
            return matrix
        except FrameworkError:
            raise
        except Exception as cause:
            raise FrameworkError("DATA_INVALID", path="preprocessing.features") from cause


def fit_preprocessor(
    train: DatasetRef, spec: FeatureSpec, context: RunContext
) -> FittedPreprocessor:
    try:
        spec = FeatureSpec.model_validate(
            spec.model_dump() if isinstance(spec, FeatureSpec) else spec
        )
    except ValueError as cause:
        raise ConfigError("preprocessing", "invalid_feature_spec") from cause
    CapabilityRegistry([PREPROCESS]).require(
        CapabilityRequest(operation="preprocess", engine="pandas", profile="local"),
        allowed=context.allowed_capabilities,
        path="preprocessing",
    )
    try:
        frame, signature = _frame(train, spec)
        if frame.empty or frame.notna().sum().eq(0).any():
            raise ValueError("learnable_training_features_required")
        from sklearn.compose import ColumnTransformer
        from sklearn.feature_selection import VarianceThreshold
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        branches = []
        if spec.numeric:
            steps = []
            if spec.numeric_imputation != "none":
                steps.append(
                    (
                        "impute",
                        SimpleImputer(strategy=spec.numeric_imputation, keep_empty_features=True),
                    )
                )
            if spec.scaler == "standard":
                steps.append(("scale", StandardScaler()))
            branches.append(("numeric", Pipeline(steps) if steps else "passthrough", spec.numeric))
        if spec.categorical:
            steps = []
            if spec.categorical_imputation != "none":
                steps.append(
                    (
                        "impute",
                        SimpleImputer(
                            strategy=spec.categorical_imputation, keep_empty_features=True
                        ),
                    )
                )
            steps.append(
                (
                    "encode",
                    OneHotEncoder(handle_unknown=spec.unknown_categories, sparse_output=True),
                )
            )
            branches.append(("categorical", Pipeline(steps), spec.categorical))
        steps = [
            (
                "columns",
                ColumnTransformer(branches, remainder="drop", sparse_threshold=1.0, n_jobs=1),
            )
        ]
        if spec.selector == "variance":
            steps.append(("select", VarianceThreshold()))
        pipeline = Pipeline(steps).fit(frame)
        names = pipeline.get_feature_names_out().tolist()
        if not names or len(names) != len(set(names)):
            raise ValueError("unique_nonempty_feature_signature_required")
        result = FittedPreprocessor(
            input_signature=signature,
            feature_signature=tuple(
                ColumnSpec(name=name, dtype="float64", nullable=False) for name in names
            ),
            _configuration=spec.model_dump_json(),
            _pipeline=pipeline,
        )
        result.transform(train)
        return result
    except FrameworkError:
        raise
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="preprocessing.train") from cause
