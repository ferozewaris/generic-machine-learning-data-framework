from time import monotonic

import pytest

from gmldf.automl.workers import TrainingBudget, TrainingStopped
from gmldf.core.types import RunContext, RunIdentity

pytestmark = pytest.mark.integration


def context(**updates):
    return RunContext(
        identity=RunIdentity(
            run_id="run",
            attempt_id="attempt",
            config_digest="sha256:" + "a" * 64,
            code_version="test",
            environment={"python": "3.11"},
        ),
        artifact_root="file:///tmp/spark-budget",
        **updates,
    )


def test_spark_budget_restores_caller_job_properties_and_preserves_session(spark):
    from gmldf.automl.spark_workers import run_in_spark

    sc = spark.sparkContext
    keys = ("spark.jobGroup.id", "spark.job.description", "spark.job.interruptOnCancel")
    before = {key: sc.getLocalProperty(key) for key in keys}
    sc.setJobGroup("caller-group", "caller work", interruptOnCancel=False)
    try:
        expected = {key: sc.getLocalProperty(key) for key in keys}
        budget = TrainingBudget(context(), 20.0)
        own = []

        def operation():
            own.append(sc.getLocalProperty("spark.jobGroup.id"))
            return spark.range(5).count()

        assert run_in_spark(operation, session=spark, budget=budget) == 5
        assert own[0].startswith("gmldf_") and own[0] != "caller-group"
        assert {key: sc.getLocalProperty(key) for key in keys} == expected
        assert spark.range(2).count() == 2
    finally:
        for key, value in before.items():
            sc.setLocalProperty(key, value)


def test_spark_budget_cancels_only_owned_active_job_and_keeps_host_usable(spark):
    from gmldf.automl.spark_workers import run_in_spark

    sc = spark.sparkContext
    active = []

    def cancelled():
        jobs = sc.statusTracker().getActiveJobsIds()
        if len(jobs):
            active.extend(jobs)
            return True
        return False

    budget = TrainingBudget(context(cancelled=cancelled), 20.0)

    def slow():
        def pause(rows):
            import time

            list(rows)
            time.sleep(15)

        sc.parallelize(range(4), 2).foreachPartition(pause)

    started = monotonic()
    with pytest.raises(TrainingStopped) as caught:
        run_in_spark(slow, session=spark, budget=budget)
    assert caught.value.reason == "cancelled" and active
    assert monotonic() - started < 12
    assert spark.range(2).count() == 2


def test_spark_budget_deadline_stops_owned_work_and_restores_job_group(spark):
    from gmldf.automl.spark_workers import run_in_spark

    sc = spark.sparkContext
    previous = sc.getLocalProperty("spark.jobGroup.id")

    def slow():
        def pause(rows):
            import time

            list(rows)
            time.sleep(15)

        sc.parallelize(range(2), 1).foreachPartition(pause)

    budget = TrainingBudget(context(), 1.0)
    started = monotonic()
    with pytest.raises(TrainingStopped) as caught:
        run_in_spark(slow, session=spark, budget=budget)
    assert caught.value.reason == "deadline" and monotonic() - started < 12
    assert sc.getLocalProperty("spark.jobGroup.id") == previous
    assert spark.range(2).count() == 2


def test_spark_budget_leaves_concurrent_caller_job_running(spark):
    from concurrent.futures import ThreadPoolExecutor

    from gmldf.automl.spark_workers import run_in_spark

    sc = spark.sparkContext

    def other_job():
        def pause(value):
            import time

            time.sleep(3)
            return value

        sc.setJobGroup("caller-other", "other job", interruptOnCancel=False)
        return sc.parallelize([7], 1).map(pause).sum()

    def slow():
        def pause(rows):
            import time

            list(rows)
            time.sleep(15)

        sc.parallelize(range(2), 1).foreachPartition(pause)

    active = []

    def cancel_when_both_active():
        jobs = sc.statusTracker().getActiveJobsIds()
        if len(jobs) >= 2:
            active.extend(jobs)
            return True
        return False

    with ThreadPoolExecutor(max_workers=1) as executor:
        other = executor.submit(other_job)
        budget = TrainingBudget(context(cancelled=cancel_when_both_active), 12.0)
        with pytest.raises(TrainingStopped) as caught:
            run_in_spark(slow, session=spark, budget=budget)
        assert caught.value.reason == "cancelled" and active
        assert other.result(timeout=10) == 7
    assert spark.range(2).count() == 2


@pytest.mark.parametrize("master", ["local-cluster[2,1,1024]", "yarn", "spark://unverified:7077"])
def test_spark_budget_rejects_unverified_cluster_modes_before_work(spark, monkeypatch, master):
    from gmldf.automl.spark_workers import run_in_spark
    from gmldf.core.errors import FrameworkError

    monkeypatch.setattr(spark.sparkContext, "master", master)

    def forbidden():
        raise AssertionError("unverified_spark_work")

    with pytest.raises(FrameworkError, match="CAPABILITY_UNSUPPORTED"):
        run_in_spark(forbidden, session=spark, budget=TrainingBudget(context(), 20.0))
