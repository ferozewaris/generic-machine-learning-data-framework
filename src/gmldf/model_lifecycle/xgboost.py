"""Explicit trusted CPU Booster loading with fitted preprocessing identity checks."""

import json
import math

from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.automl.candidates.xgboost import (
    CAPABILITIES,
    DEPENDENCIES,
    XGBoostModel,
    XGBoostParams,
    native_xgboost,
)
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec
from gmldf.model_lifecycle.predictor import validate_fit_cutoff
from gmldf.processing.preprocessing import FeatureSpec, FittedPreprocessor


def load_xgboost(result, reference, context):
    pipeline = result.pipeline
    selected = next(r for r in result.candidates if r.trial_id == pipeline.selected_trial_id)
    profile = next(
        (c for c in CAPABILITIES if c.algorithm == selected.algorithm and c.task == pipeline.task),
        None,
    )
    if profile is None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.pipeline")
    declaration = profile.model_copy(update={"operation": "load", "id": "local_pickle_load"})
    CapabilityRegistry([declaration]).require(
        CapabilityRequest(
            operation="load",
            engine="pandas",
            profile="local",
            task=pipeline.task,
            algorithm=selected.algorithm,
        ),
        allowed=context.allowed_capabilities,
        path="model.pipeline",
    )
    if pipeline.dependencies != {**DEPENDENCIES, **runtime_dependencies()}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.dependencies")
    sdk = native_xgboost()
    fit = result.refit_fit if result.refit_model is not None else result.evaluated_fit
    try:
        import pickle

        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline

        parameters = XGBoostParams.model_validate(selected.parameters).model_dump(mode="json")
        if (
            fit.row_count <= 0
            or not result.feature_signature
            or len(pipeline.preprocessing) != 1
            or result.predictions.engine != "pandas"
            or parameters != selected.parameters
        ):
            raise ValueError("complete_xgboost_signature_required")
        native = pickle.loads(pipeline.content)
        if (
            type(native) is not XGBoostModel
            or type(native._booster) is not sdk.Booster
            or type(native.preprocessing) is not FittedPreprocessor
        ):
            raise ValueError("native_fitted_booster_required")
        validate_fit_cutoff(native, fit)
        preprocessing = native.preprocessing
        features = FeatureSpec.model_validate_json(preprocessing._configuration)
        if (
            native.task != pipeline.task
            or native.algorithm != selected.algorithm
            or native.parameters != parameters
            or native.seed != selected.seed
            or selected.seed is not None
            and (type(selected.seed) is not int or not 0 <= selected.seed < 2**32)
            or native.fit_rows != fit.row_count
            or tuple(result.feature_signature) != preprocessing.input_signature
            or pipeline.preprocessing != [preprocessing._configuration]
            or features.features != [c.name for c in result.feature_signature]
        ):
            raise ValueError("native_fit_identity_mismatch")
        transformer = preprocessing._pipeline
        if (
            type(transformer) is not Pipeline
            or type(transformer.named_steps.get("columns")) is not ColumnTransformer
            or transformer.n_features_in_ != len(features.features)
            or transformer.get_feature_names_out().tolist()
            != [c.name for c in preprocessing.feature_signature]
            or native._booster.num_features() != len(preprocessing.feature_signature)
            or native._booster.num_boosted_rounds() != parameters["n_estimators"]
        ):
            raise ValueError("matching_fitted_feature_pipeline_required")
        classes = native.classes
        if pipeline.task == "classification":
            if (
                len(classes) < 2
                or type(classes[0]) not in {str, int}
                or any(type(v) is not type(classes[0]) for v in classes)
                or tuple(sorted(set(classes))) != classes
                or list(classes) != list(pipeline.class_labels)
            ):
                raise ValueError("matching_class_order_required")
            objective = "binary:logistic" if len(classes) == 2 else "multi:softprob"
            dtype = "string" if type(classes[0]) is str else "int64"
            columns = [
                ColumnSpec(name="prediction", dtype=dtype, nullable=False),
                *[
                    ColumnSpec(name=f"probability_{i}", dtype="float64", nullable=False)
                    for i in range(len(classes))
                ],
            ]
        else:
            if classes or pipeline.class_labels:
                raise ValueError("regression_has_no_classes")
            objective = "reg:squarederror"
            columns = [ColumnSpec(name="prediction", dtype="float64", nullable=False)]
        if result.predictions.columns != columns:
            raise ValueError("matching_prediction_signature_required")
        state = json.loads(native._booster.save_config())["learner"]
        generic = state["generic_param"]
        trees = state["gradient_booster"]
        if (
            generic["device"] != "cpu"
            or int(generic["nthread"]) != 1
            or int(generic["seed"]) != (native.seed if native.seed is not None else 0)
            or trees["name"] != "gbtree"
            or trees["gbtree_train_param"]["tree_method"] != "hist"
            or state["learner_train_param"]["objective"] != objective
            or int(state["learner_model_param"]["num_class"])
            != (len(classes) if len(classes) > 2 else 0)
        ):
            raise ValueError("matching_cpu_booster_required")
        actual = trees["tree_train_param"]
        if any(
            not math.isclose(float(actual[k]), v, rel_tol=1e-6, abs_tol=1e-8)
            for k, v in parameters.items()
            if k != "n_estimators"
        ):
            raise ValueError("matching_booster_parameters_required")
        return native, result.with_model_reference(reference)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause
