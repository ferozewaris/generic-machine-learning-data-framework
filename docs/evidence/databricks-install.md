# Databricks installation evidence

Status: blocked on an existing authorized host. Local contracts do not certify a
Databricks Runtime. The connector's native profile remains planned pending T068
workspace evidence. No installation, job, cluster or image is managed remotely.

Install the built base wheel into an approved existing Python environment using
that host's supported installation procedure. Do not force-install the Spark extra
on top of vendor-managed Spark. Candidate native dependencies are currently
PySpark4.3.0/Py4J0.10.9.9; a mismatch produces a safe dependency hint rather than
silently replacing host packages. A different runtime needs its own evidence.
Base-package isolation is covered locally; repeat it on the actual host.

`examples/environments/databricks/install.py` exposes
`installation_report(existing_session, workspace="approved-hostname")`. The caller
passes the already-created session; the probe reads explicit workspace/runtime
metadata and package versions, does not install anything and returns
`scope: installation_only`. A compatible install does not verify connector access.

To run the integration gate, supply a pytest plugin with a fixture named
`provided_databricks_session` that returns your explicitly supplied existing
session, and set `GMLDF_TEST_DATABRICKS_HOST_APPROVED=1` and
`GMLDF_TEST_DATABRICKS_HOST_WORKSPACE` to the approved hostname. Invoke pytest
inside that host, with the plugin passed to `pytest.main(..., plugins=[plugin])`:

```sh
python -m pytest tests/integration/execution/test_databricks_install.py -m integration -q
```

The test writes installation.json under its temporary evidence directory. Preserve
it with host/runtime ID, CPU architecture, package resolution and the test result.
No notebook global, getActiveSession, implicit SparkSession creation or job API is
used. Missing authorization/fixture is a failing gate, not passing skipped evidence.
