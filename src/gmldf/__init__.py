"""Configuration-driven data and machine learning workflows."""

from importlib.metadata import version

__version__ = version("gmldf")

from gmldf.execution.api import run as run
from gmldf.execution.context import HostContext as HostContext
