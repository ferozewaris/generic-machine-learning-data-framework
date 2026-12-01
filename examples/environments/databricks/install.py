"""Inspect a caller-supplied Databricks installation; does not install or launch anything."""

import platform
from importlib.metadata import PackageNotFoundError, version

from gmldf import HostContext, __version__
from gmldf.core.config import ConnectionSpec
from gmldf.core.errors import DependencyHint, FrameworkError
from gmldf.data_io import databricks


def installation_report(session, *, workspace):
    capability = databricks.DatabricksSparkReader.capabilities[0]
    actual = {}
    for package, expected in capability.dependencies.items():
        try:
            actual[package] = version(package)
        except PackageNotFoundError as cause:
            raise FrameworkError(
                "CAPABILITY_UNSUPPORTED",
                path=f"dependencies.{package}",
                dependency=DependencyHint(
                    package=package,
                    expected_version=expected,
                    install_extra="spark",
                    reason="missing",
                ),
            ) from cause
        if actual[package] != expected:
            raise FrameworkError(
                "CAPABILITY_UNSUPPORTED",
                path=f"dependencies.{package}",
                dependency=DependencyHint(
                    package=package,
                    expected_version=expected,
                    install_extra="spark",
                    reason="version_mismatch",
                ),
            )
    selected, _ = databricks.native_session(
        ConnectionSpec(options={"mode": "native", "server_hostname": workspace}),
        HostContext(engine_session=session, session_engine="spark"),
    )
    if selected.version != actual["pyspark"]:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="databricks.spark_runtime")
    return {
        "host": "databricks",
        "scope": "installation_only",
        "connector_status": capability.status,
        "environment": {
            "gmldf": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "spark_runtime": selected.version,
            **actual,
        },
    }
