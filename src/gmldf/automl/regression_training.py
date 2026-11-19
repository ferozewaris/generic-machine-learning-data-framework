"""Explicit regression protocol binding for shared bounded supervised training."""

from gmldf.automl.candidates.sklearn_regression import CAPABILITIES
from gmldf.automl.candidates.xgboost import CAPABILITIES as XGBOOST_CAPABILITIES
from gmldf.automl.regression import (
    regression_features,
    split_regression_data,
    validate_regression_spec,
)
from gmldf.automl.supervised_training import SupervisedTrainer
from gmldf.processing.preprocessing import PREPROCESS


class RegressionTrainer(SupervisedTrainer):
    task = "regression"
    capabilities = (
        *CAPABILITIES,
        *[c for c in XGBOOST_CAPABILITIES if c.task == "regression"],
        PREPROCESS,
    )
    validate_spec = staticmethod(validate_regression_spec)
    feature_spec = staticmethod(regression_features)

    def split(self, dataset, spec):
        return split_regression_data(dataset, spec)
