"""Explicit univariate Prophet forecasts with native JSON-compatible fitted state."""

from typing import Annotated, Any, Literal

from pydantic import Field, PrivateAttr, ValidationError

from gmldf.automl.candidates.origin import ForecastOrigin
from gmldf.core.config import ConfigError, Spec
from gmldf.core.errors import FrameworkError


class ProphetParams(Spec):
    growth: Literal["linear", "flat"] = "linear"
    n_changepoints: Annotated[int, Field(ge=0, le=100)] = 25
    changepoint_range: Annotated[float, Field(gt=0, le=1)] = 0.8
    changepoint_prior_scale: Annotated[float, Field(gt=0, le=100)] = 0.05
    seasonality_prior_scale: Annotated[float, Field(gt=0, le=100)] = 10.0
    seasonality_mode: Literal["additive", "multiplicative"] = "additive"
    yearly_seasonality: Annotated[int, Field(ge=0, le=20)] = 0
    weekly_seasonality: Annotated[int, Field(ge=0, le=20)] = 0
    daily_seasonality: Annotated[int, Field(ge=0, le=20)] = 0
    maxiter: Annotated[int, Field(ge=1, le=10000)] = 1000


class ProphetModel(ForecastOrigin):
    parameters: ProphetParams
    seed: Annotated[int, Field(ge=0, le=2**32 - 1)] | None
    _native: Any = PrivateAttr(default=None)

    @property
    def native(self):
        return self._native

    def forecast(self, horizon: int):
        dates = self.future_dates(horizon)
        if self.native is None:
            raise FrameworkError("EXECUTION_FAILED", path="ml.model")
        import numpy as np
        import pandas as pd

        try:
            future = pd.DataFrame({"ds": dates.tz_localize(None)})
            predicted = self.native.predict(future)
            values = predicted["yhat"].to_numpy(dtype="float64", copy=True)
            if (
                len(values) != horizon
                or not predicted["ds"].equals(future["ds"])
                or not np.isfinite(values).all()
            ):
                raise ValueError("finite_matching_forecast_required")
            return pd.DataFrame({"timestamp": dates, "prediction": values})
        except Exception as cause:
            raise FrameworkError("EXECUTION_FAILED", path="ml.horizon") from cause


def fit_prophet(
    training, *, time_column: str, target: str, frequency: str, parameters: dict, seed: int | None
) -> ProphetModel:
    try:
        parameters = ProphetParams.model_validate(parameters)
    except (ValidationError, TypeError) as cause:
        raise ConfigError("ml.algorithms.parameters", "invalid_prophet_parameters") from cause
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ConfigError("ml.tuning.seed", "supported_random_seed_required")
    import numpy as np
    import pandas as pd

    try:
        if not isinstance(training, pd.DataFrame) or len(training) < 2 or target == time_column:
            raise ValueError("nonempty_distinct_training_columns_required")
        values = training[target]
        dates = pd.DatetimeIndex(training[time_column])
        if (
            not (
                pd.api.types.is_integer_dtype(values.dtype)
                or pd.api.types.is_float_dtype(values.dtype)
            )
            or values.isna().any()
            or not np.isfinite(values.to_numpy(dtype=float)).all()
            or pd.api.types.is_integer_dtype(values.dtype)
            and not values.map(lambda v: int(float(v)) == int(v)).all()
            or dates.tz is None
            or dates.hasnans
            or not dates.is_unique
            or not dates.is_monotonic_increasing
        ):
            raise ValueError("finite_exact_targets_and_utc_lattice_required")
        dates = dates.tz_convert("UTC")
        if not dates.equals(pd.date_range(dates[0], periods=len(dates), freq=frequency)):
            raise ValueError("regular_training_lattice_required")
        model = ProphetModel(
            cutoff=dates[-1],
            frequency=frequency,
            time_column=time_column,
            target=target,
            parameters=parameters,
            seed=seed,
        )
        frame = pd.DataFrame(
            {"ds": dates.tz_localize(None), "y": values.to_numpy(dtype=float, copy=True)}
        )
    except Exception as cause:
        raise FrameworkError("DATA_INVALID", path="ml.target") from cause
    try:
        from prophet import Prophet

        settings = parameters.model_dump(exclude={"maxiter"})
        native = Prophet(
            **settings, mcmc_samples=0, uncertainty_samples=0, stan_backend="CMDSTANPY"
        )
        native.stan_backend.set_options(newton_fallback=False)
        native.fit(
            frame, seed=seed if seed is not None else 0, algorithm="LBFGS", iter=parameters.maxiter
        )
        if not all(np.isfinite(v).all() for v in native.params.values()):
            raise ValueError("finite_fitted_parameters_required")
        model._native = native
        return model
    except Exception as cause:
        raise FrameworkError("EXECUTION_FAILED", path="ml.algorithms") from cause
