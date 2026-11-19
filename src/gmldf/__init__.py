"""Configuration-driven data and machine learning workflows."""

from importlib.metadata import version

__version__ = version("gmldf")
__all__ = ["HostContext", "run", "__version__"]


def __getattr__(name):
    if name == "run":
        from gmldf.execution.api import run

        return run
    if name == "HostContext":
        from gmldf.execution.context import HostContext

        return HostContext
    raise AttributeError(name)
