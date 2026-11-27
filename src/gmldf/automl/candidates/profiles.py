"""Verified native forecasting dependency profiles, without orchestration imports."""

import platform
from importlib.metadata import version

from gmldf.core.capabilities import Capability
from gmldf.core.runtime_profiles import PANDAS_LOCAL

NAIVE_LAST = Capability(
    id="pandas_naive_last",
    operation="fit",
    engine="pandas",
    profile="local",
    task="forecasting",
    algorithm="naive.last",
    status="verified",
    install_extra="pandas",
    dependencies=PANDAS_LOCAL,
)


ARIMA = Capability(
    id="pandas_arima",
    operation="fit",
    engine="pandas",
    profile="local",
    task="forecasting",
    algorithm="statsmodels.arima",
    status="verified",
    install_extra="arima",
    dependencies={
        **NAIVE_LAST.dependencies,
        "statsmodels": "0.15.0",
        "scipy": "1.17.1",
        "patsy": "1.0.3",
        "packaging": "26.3",
        "formulaic": "1.2.2",
        "interface-meta": "2.0.1",
        "narwhals": "2.28.0",
        "wrapt": "2.5.2",
        "typing-extensions": "4.16.0",
    },
)


PROPHET = Capability(
    id="pandas_prophet",
    operation="fit",
    engine="pandas",
    profile="local",
    task="forecasting",
    algorithm="prophet",
    status="verified",
    install_extra="prophet",
    dependencies={
        "pandas": "3.1.1",
        "numpy": "2.4.6",
        "python-dateutil": "2.9.0.post0",
        "six": "1.17.0",
        "tzdata": "2026.6",
        "prophet": "1.5.0",
        "cmdstanpy": "1.3.2",
        "holidays": "0.86",
        "matplotlib": "3.11.2",
        "contourpy": "1.3.3",
        "cycler": "0.12.1",
        "fonttools": "4.68.0",
        "kiwisolver": "1.5.1",
        "pillow": "13.0.0",
        "pyparsing": "3.3.3",
        "stanio": "0.5.1",
        "tqdm": "4.70.1",
        "packaging": "26.3",
    },
)

FORECAST_PROFILES = {p.algorithm: p for p in (NAIVE_LAST, ARIMA, PROPHET)}


def runtime_dependencies() -> dict[str, str]:
    return {
        **{package: version(package) for package in ("gmldf", "pydantic", "pydantic-core")},
        "python": platform.python_version(),
    }
