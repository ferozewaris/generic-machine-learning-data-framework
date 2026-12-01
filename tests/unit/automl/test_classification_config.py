import pytest

from gmldf.core.config import ConfigError, MLSpec
from gmldf.core.errors import FrameworkError


def spec(preprocessing):
    return MLSpec.model_validate(
        {
            "task": "classification",
            "target": "label",
            "features": ["x", "category"],
            "preprocessing": preprocessing,
            "algorithms": [{"name": "sklearn.logistic_regression"}],
            "evaluation": {"metric": "accuracy"},
            "tuning": {"max_trials": 3, "timeout_seconds": 30.0},
            "split": {
                "method": "stratified_holdout",
                "validation_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        }
    )


def test_ml_config_carries_explicit_fold_preprocessing_roles_and_policies():
    from gmldf.automl.classification import classification_features

    config = spec(
        {
            "numeric": ["x"],
            "categorical": ["category"],
            "numeric_imputation": "median",
            "scaler": "standard",
            "unknown_categories": "ignore",
        }
    )
    features = classification_features(config)
    assert features.features == config.features
    assert features.numeric == ["x"] and features.categorical == ["category"]
    assert features.numeric_imputation == "median" and features.unknown_categories == "ignore"


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"numeric": ["x", "label"], "categorical": ["category"]},
        {"features": ["label"], "numeric": ["label"]},
        {"numeric": ["x"], "categorical": ["category"], "arbitrary_transform": "eval"},
    ],
)
def test_invalid_or_incomplete_preprocessing_cannot_override_feature_intent(value):
    from gmldf.automl.classification import classification_features

    with pytest.raises(ConfigError, match="preprocessing"):
        classification_features(spec(value))


def test_forecasting_rejects_unimplemented_preprocessing_instead_of_ignoring_it():
    from gmldf.automl.forecasting import _require_univariate_mae

    config = MLSpec.model_validate(
        {
            "task": "forecasting",
            "preprocessing": {"scaler": "standard"},
            "algorithms": [{"name": "naive.last"}],
            "evaluation": {"metric": "mae"},
            "tuning": {"max_trials": 1, "timeout_seconds": 30.0},
        }
    )
    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED") as caught:
        _require_univariate_mae(config)
    assert caught.value.error.path == "ml.preprocessing"
