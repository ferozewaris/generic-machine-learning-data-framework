"""Trusted native Prophet JSON loading; no fit or pickle deserialization."""

import json

from gmldf.automl.candidates.profiles import PROPHET, runtime_dependencies
from gmldf.automl.candidates.prophet import ProphetModel, ProphetParams
from gmldf.core.capabilities import CapabilityRegistry, CapabilityRequest
from gmldf.core.errors import FrameworkError
from gmldf.core.types import ColumnSpec


def load_prophet(result, reference, context):
    pipeline = result.pipeline
    selected = next(r for r in result.candidates if r.trial_id == pipeline.selected_trial_id)
    if selected.algorithm != "prophet":
        raise FrameworkError("DATA_INVALID", path="model.pipeline")
    declaration = PROPHET.model_copy(update={"operation": "load", "id": "local_model_bundle_load"})
    CapabilityRegistry([declaration]).require(
        CapabilityRequest(
            operation="load",
            engine="pandas",
            profile="local",
            task="forecasting",
            algorithm="prophet",
        ),
        allowed=context.allowed_capabilities,
        path="model.pipeline",
    )
    if pipeline.dependencies != {**PROPHET.dependencies, **runtime_dependencies()}:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="model.dependencies")
    fit = result.refit_fit if result.refit_model is not None else result.evaluated_fit
    try:
        import numpy as np
        import pandas as pd
        from prophet.serialize import model_from_json

        parameters = ProphetParams.model_validate(selected.parameters)
        state = json.loads(pipeline.content)
        if set(state) != {"model", "native"}:
            raise ValueError("explicit_prophet_state_required")
        native = ProphetModel.model_validate(state["model"])
        if (
            pipeline.preprocessing
            or pipeline.class_labels
            or fit.row_count < 2
            or fit.cutoff is None
            or native.cutoff != fit.cutoff
            or native.parameters != parameters
            or parameters.model_dump(mode="json") != selected.parameters
            or native.seed != selected.seed
            or result.feature_signature
            != [ColumnSpec(name=native.time_column, dtype="timestamp", nullable=False)]
            or result.predictions.engine != "pandas"
            or result.predictions.columns
            != [
                ColumnSpec(name="timestamp", dtype="timestamp", nullable=False),
                ColumnSpec(name="prediction", dtype="float64", nullable=False),
            ]
        ):
            raise ValueError("matching_prophet_fit_identity_required")
        model = model_from_json(json.dumps(state["native"], allow_nan=False))
        history = model.history
        dates = pd.DatetimeIndex(history["ds"])
        expected = pd.date_range(
            end=native.cutoff, periods=fit.row_count, freq=native.frequency
        ).tz_localize(None)
        settings = parameters.model_dump(exclude={"maxiter", "n_changepoints"})
        seasonalities = {}
        for name, period in (("yearly", 365.25), ("weekly", 7), ("daily", 1)):
            order = getattr(parameters, f"{name}_seasonality")
            if order:
                seasonalities[name] = {
                    "period": period,
                    "fourier_order": order,
                    "prior_scale": parameters.seasonality_prior_scale,
                    "mode": parameters.seasonality_mode,
                    "condition_name": None,
                }
        expected_params = {"k", "m", "delta", "sigma_obs", "beta"}
        if history["y"].nunique() != 1:
            expected_params |= {"lp__", "trend"}
        if (
            len(history) != fit.row_count
            or dates.tz is not None
            or not dates.equals(expected)
            or not pd.DatetimeIndex(model.history_dates).equals(dates)
            or not np.isfinite(history["y"].to_numpy(dtype=float)).all()
            or any(getattr(model, name) != value for name, value in settings.items())
            or model.n_changepoints
            != min(parameters.n_changepoints, int(fit.row_count * parameters.changepoint_range) - 1)
            or model.seasonalities != seasonalities
            or model.extra_regressors
            or model.holidays is not None
            or model.country_holidays is not None
            or model.mcmc_samples != 0
            or model.uncertainty_samples != 0
            or model.fit_kwargs
            != {
                "seed": native.seed if native.seed is not None else 0,
                "algorithm": "LBFGS",
                "iter": parameters.maxiter,
            }
            or set(model.params) != expected_params
            or any(not np.isfinite(v).all() for v in model.params.values())
        ):
            raise ValueError("matching_native_prophet_state_required")
        native._native = model
        return native, result.with_model_reference(reference)
    except FrameworkError:
        raise
    except MemoryError as cause:
        raise FrameworkError("RESOURCE_LIMIT", path="model.pipeline") from cause
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="model.pipeline") from cause
