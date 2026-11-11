"""Local prediction capability metadata without native or AutoML imports."""

from gmldf.core.capabilities import Capability
from gmldf.core.runtime_profiles import PANDAS_LOCAL

LOCAL_PREDICT = Capability(
    id="local_forecast_predict",
    operation="predict",
    engine="pandas",
    profile="local",
    status="verified",
    dependencies=PANDAS_LOCAL,
    install_extra="pandas",
)
