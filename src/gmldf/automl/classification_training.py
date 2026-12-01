"""Classification protocol binding for the shared bounded supervised runner."""

from gmldf.automl.candidates.sklearn_classification import CAPABILITIES
from gmldf.automl.candidates.xgboost import CAPABILITIES as XGBOOST_CAPABILITIES
from gmldf.automl.classification import (
    classification_features,
    split_classification_data,
    validate_classification_spec,
)
from gmldf.automl.supervised_training import SupervisedTrainer
from gmldf.processing.preprocessing import PREPROCESS


class ClassificationTrainer(SupervisedTrainer):
    task = "classification"
    capabilities = (
        *CAPABILITIES,
        *[c for c in XGBOOST_CAPABILITIES if c.task == "classification"],
        PREPROCESS,
    )
    validate_spec = staticmethod(validate_classification_spec)
    feature_spec = staticmethod(classification_features)

    def split(self, dataset, spec):
        return split_classification_data(dataset, spec)
