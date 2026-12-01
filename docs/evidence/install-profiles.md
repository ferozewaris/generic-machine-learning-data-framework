# Independent optional installation profiles

The machine-readable [index](../../requirements/compatibility-index.json) covers
base plus all 20 runtime extras. Each profile has a complete, exact runtime
resolution under [requirements/locks](../../requirements/locks), independently
resolved and installed with standard pip on CPython3.11.18/macOS arm64. The `dev`
extra is test/build tooling, outside the runtime matrix.

## Reproduce a selected installation

From the checkout, build the package and install the selected current wheel in a
fresh Python environment. For example:

```sh
python -m build --no-isolation
python3.11 -m venv /tmp/gmldf-pandas-demo
/tmp/gmldf-pandas-demo/bin/python -m pip install -r requirements/locks/pandas-py311-macos-arm64.txt 'dist/gmldf-0.1.0a1-py3-none-any.whl[pandas]'
/tmp/gmldf-pandas-demo/bin/python -m pip check
```

Use a fresh environment path for each attempt. These commands require the recorded
interpreter/architecture and access to matching wheels. The package is not on PyPI.
No single environment combining every extra is claimed. In particular, Spark/ML
uses PySpark4.3.0 while Delta uses PySpark4.2.0/Delta4.4.1; keep those environments
separate. Databricks native processing also needs its approved caller-provided
Spark runtime rather than merely its external SQL extra.

## Gate and evidence boundaries

`tests/integration/execution/test_install_profiles.py` creates an independent
standard-library virtual environment for every profile. It installs the explicit
current package wheel and full lock from an offline wheelhouse, runs `pip check`,
checks exact installed versions, and imports selected modules with `python -I`
outside the source tree. A child probe verifies that importing the public library
API did not import ML, dataframe, Spark or cloud SDK dependencies. The base case
also runs offline validation and confirms a useful missing-pandas error before
creating a run directory. See [development](../development.md) for preparation.

The installation gate does not create service clients, authenticate, provision
resources or run native model fits. Existing behavioral evidence remains in
[compatibility](../compatibility.md) and the connector/host guides.

| Profiles | Installation/runtime limit |
|---|---|
| base, pandas, parquet, arima, prophet, transfer, duckdb, polars, sklearn | Independent pinned installations and imports; local behavior has separate evidence |
| spark, spark_ml, delta | Imports do not start a JVM; native gates additionally require compatible Java, and Delta requires its Maven jars |
| xgboost | This macOS profile scopes the OpenMP lookup to the installed sklearn wheel's `.dylibs`; the gate records that requirement |
| mlflow | Runtime extra installs the skinny client; localhost tracking/registry behavior was tested separately with an explicit full MLflow server profile |
| s3, adls, gcs, oracle, databricks, snowflake | SDK installation/import only; public service capabilities remain planned pending real service/host evidence |
| sqlserver | Python wheel installation and `pip check` only; `pyodbc` cannot import because native `libodbc` is absent. This expected blocker is recorded explicitly, never counted as a working driver/database |

Other Python versions, Linux/Windows, container images, managed hosts, native ODBC
and real account compatibility remain unverified. A lock is an environment
resolution, not a dependency vulnerability audit or a platform certification.

Fresh offline matrix executed 2026-12-01: **21 passed in211.82s**. Twenty profiles imported their declared modules; SQL Server installed but retained the explicit missing-libodbc import blocker. No service/native-host status changed. The broader capability audit T081 remains deferred by user instruction.
