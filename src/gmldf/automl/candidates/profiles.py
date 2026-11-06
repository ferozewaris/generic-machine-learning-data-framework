"""Verified native forecasting dependency profiles, without orchestration imports."""

import platform
from importlib.metadata import version

from gmldf.core.capabilities import Capability

NAIVE_LAST = Capability(
    id="pandas_naive_last",
    operation="fit",
    engine="pandas",
    profile="local",
    task="forecasting",
    algorithm="naive.last",
    status="verified",
    install_extra="pandas",
    dependencies={
        "pandas": "3.1.1",
        "numpy": "2.4.6",
        "python-dateutil": "4.0.0",
        "tzdata": "2026.6",
    },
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


def runtime_dependencies() -> dict[str, str]:
    return {
        **{package: version(package) for package in ("gmldf", "pydantic", "pydantic-core")},
        "python": platform.python_version(),
    }
