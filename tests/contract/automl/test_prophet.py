import math

import pandas as pd
import pytest

from gmldf.core.config import ConfigError
from gmldf.core.errors import FrameworkError


def history():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01T01:00:00.123456Z", periods=120, freq="2h"),
            "value": [3 + i * 0.5 + (i % 3) * 0.01 for i in range(120)],
        }
    )


def fit(frame, **parameters):
    from gmldf.automl.candidates.prophet import fit_prophet

    return fit_prophet(
        frame,
        time_column="date",
        target="value",
        frequency="2h",
        parameters={"n_changepoints": 5, **parameters},
        seed=42,
    )


def test_native_prophet_maps_explicit_columns_and_preserves_utc_origin_without_mutation(
    monkeypatch,
):
    from prophet import Prophet
    from prophet.serialize import model_from_json, model_to_json

    from gmldf.automl.candidates.prophet import ProphetModel

    data = history()
    original = data.copy(deep=True)
    model = fit(data)
    predicted = model.forecast(3)
    assert (
        predicted["timestamp"].to_list()
        == pd.date_range(data.date.iloc[-1] + pd.Timedelta(hours=2), periods=3, freq="2h").to_list()
    )
    assert predicted["prediction"].map(math.isfinite).all()
    assert predicted["prediction"].to_list() == pytest.approx([63, 63.5, 64], abs=0.1)
    assert len(model.native.history) == 120 and model.seed == 42
    assert model.native.history.ds.dt.tz is None
    pd.testing.assert_frame_equal(original, data)
    state = model_to_json(model.native)
    restored = ProphetModel.model_validate_json(model.model_dump_json())
    restored._native = model_from_json(state)

    def forbidden(*args, **kwargs):
        raise AssertionError("inference_fit")

    monkeypatch.setattr(Prophet, "fit", forbidden)
    pd.testing.assert_frame_equal(restored.forecast(3), predicted)
    data["value"] = -9999
    pd.testing.assert_frame_equal(model.forecast(3), predicted)
    assert "history" not in model.model_dump_json()


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_changepoints": -1},
        {"changepoint_prior_scale": 0.0},
        {"changepoint_range": 1.1},
        {"seasonality_prior_scale": float("nan")},
        {"growth": "logistic"},
        {"weekly_seasonality": "auto"},
        {"weekly_seasonality": True},
        {"holidays": []},
        {"mcmc_samples": 10},
        {"maxiter": 0},
        {"stan_backend": "anything"},
    ],
)
def test_prophet_rejects_invalid_or_unsupported_settings_before_data_access(parameters):
    with pytest.raises(ConfigError):
        fit(None, **parameters)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "bad", 2**60 + 1])
def test_prophet_rejects_invalid_targets_before_fit(bad, monkeypatch):
    from prophet import Prophet

    def forbidden(*args, **kwargs):
        raise AssertionError("fit_before_validation")

    monkeypatch.setattr(Prophet, "fit", forbidden)
    data = history()
    data["value"] = pd.Series([bad] * 120)
    with pytest.raises(FrameworkError, match="DATA_INVALID"):
        fit(data)


def test_prophet_native_fit_errors_are_safe(monkeypatch):
    from prophet import Prophet

    def fail(*args, **kwargs):
        raise RuntimeError("SECRET training data")

    monkeypatch.setattr(Prophet, "fit", fail)
    with pytest.raises(FrameworkError, match="EXECUTION_FAILED") as caught:
        fit(history())
    assert "SECRET" not in str(caught.value)
