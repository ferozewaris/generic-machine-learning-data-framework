"""Bound owned local Spark job groups without stopping or reconfiguring the host."""

from threading import Event, Thread
from uuid import uuid4

from gmldf.core.errors import FrameworkError


def require_spark_session(session):
    from pyspark.sql import SparkSession

    if not isinstance(session, SparkSession) or session.version != "4.3.0":
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.spark_worker")
    sc = session.sparkContext
    if sc.master != "local" and not sc.master.startswith("local["):
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="execution.spark_worker")
    return sc


def run_in_spark(function, *args, session, budget, **kwargs):
    sc = require_spark_session(session)
    budget.check()
    group = "gmldf_" + uuid4().hex
    keys = ("spark.jobGroup.id", "spark.job.description", "spark.job.interruptOnCancel")
    previous = {key: sc.getLocalProperty(key) for key in keys}
    done, errors = Event(), []

    def watch():
        while not done.wait(0.01):
            if not errors:
                try:
                    budget.check()
                except FrameworkError as cause:
                    errors.append(cause)
            if errors:
                try:
                    # Repeat until the call ends, covering jobs submitted after the first cancel.
                    sc.cancelJobGroup(group)
                except Exception:
                    errors[0] = FrameworkError("RESOURCE_LIMIT", path="ml.spark.stop")
                    return

    monitor = Thread(target=watch, name=group, daemon=True)
    failure, result = None, None
    try:
        sc.setJobGroup(group, "gmldf training", interruptOnCancel=False)
        monitor.start()
        try:
            result = function(*args, **kwargs)
        except Exception as cause:
            failure = cause
    finally:
        done.set()
        if monitor.ident is not None:
            monitor.join(timeout=2.0)
        for key, value in previous.items():
            sc.setLocalProperty(key, value)
    if monitor.is_alive():
        raise FrameworkError("RESOURCE_LIMIT", path="ml.spark.monitor")
    if errors:
        raise errors[0] from failure
    budget.check()
    if failure is not None:
        raise failure
    return result
