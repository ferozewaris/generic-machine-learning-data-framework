# Development

Initial tested interpreter: CPython 3.11.18 on macOS arm64. Use an isolated virtual environment; the system Python may be too old.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev,pandas,parquet,arima,sklearn,polars,duckdb,xgboost,prophet]'
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs" \
  .venv/bin/python -m pytest tests/unit tests/contract tests/e2e -m 'not integration' -q
.venv/bin/python -m ruff check src tests examples
.venv/bin/python -m ruff format --check src tests examples
.venv/bin/python -m build
```

An equivalent Python 3.11+ virtual environment and pip installation also work; uv is a development convenience, not a runtime dependency.

The base currently depends on Pydantic and PyYAML only. `dev` adds pytest, Ruff, build tooling and the pinned Hatchling backend for offline no-isolation builds. The `pandas` extra pins the tested local CSV backend profile. The `parquet` extra adds pinned PyArrow26.0.1; local Parquet providers are verified for this pinned profile. The `arima` extra pins the tested statsmodels0.15.0 profile and its runtime dependencies. The optional profiles are indexed in requirements/compatibility-index.json. Service connectors remain planned until native evidence exists; SDK installation alone does not establish support.

For base-only core checks, install `.[dev]` and run `.venv/bin/python -m pytest tests/unit/core tests/contract/core tests/unit/test_install.py -q`. The full current suite additionally requires `.[pandas,parquet,arima,sklearn,polars,duckdb,xgboost,prophet]` for native data paths and actual forecasting candidate fits; unavailable optional profiles are not treated as skipped passes.

For the initial package check, run `.venv/bin/python -m pytest tests/unit/test_install.py -q`. It imports the installed package in an isolated subprocess and checks metadata and optional-backend isolation.

Build artifacts stay under ignored `dist/`; nothing is published automatically. Public package-name availability, other Python versions, Linux images, and cloud/platform integrations require separate verification.

The data-recipe e2e test builds the current wheel and installs it with standard pip into a fresh environment without system site packages. Prepare an offline wheelhouse once for your Python/OS architecture (from an environment that has pip):

```sh
.venv/bin/python -m build --no-isolation
python -m pip download --only-binary=:all: --dest build/wheelhouse 'dist/gmldf-0.1.0a1-py3-none-any.whl[dev,pandas,parquet,arima,sklearn,polars,duckdb,xgboost,prophet]'
.venv/bin/python -m pytest tests/e2e/test_data_only.py -q
```

Use `GMLDF_WHEELHOUSE=/absolute/path` for another prepared wheel directory. Missing dependency wheels fail the test with an installation error; they are never skipped or fetched by the test. Downloaded wheels stay under ignored `build/`. The test always rebuilds the package under test, so a previously downloaded package wheel cannot hide source changes. `venv`/`ensurepip` must be available in the selected Python installation.

The complete local milestone additionally runs `tests/e2e/test_clean_install.py`.
Its base and full local environments use `requirements/local.txt` constraints and
`pip check`; no optional dependency is borrowed from the development environment.

The `sklearn` extra pins scikit-learn1.9.1 and its tested runtime dependencies
for fold-fitted preprocessing and explicit prior/logistic classification plus mean/Ridge regression and bounded KMeans clustering.
`requirements/sklearn.txt` records that independent resolution; the native recipe
and trusted loading also pass in a clean sklearn-only environment.

The `polars` extra supports the native local CSV/data profile with no pandas,
NumPy or Arrow dependency. Run `examples/data-polars/workflow.yaml` through the
same Python/CLI API. Independent constraints are in `requirements/polars.txt`.

The `duckdb` extra pins DuckDB2.0.0 and pytz2026.6 for native row operations;
`requirements/duckdb.txt` records the independently tested install resolution.
Its native CSV profile also runs through normal Python/CLI runtime binding.

Spark processing has an independent `.[dev,spark]` profile constrained by
`requirements/spark.txt`, with no pandas/NumPy/Arrow requirement. Its integration
suite needs an installed JDK 21 and localhost JVM communication. Run explicitly:

```sh
JAVA_HOME=/absolute/path/to/jdk/Contents/Home SPARK_LOCAL_IP=127.0.0.1 \
  .venv/bin/python -m pytest tests/integration/processing -m integration -q
```

The fixture starts/stops only its own local session and scopes worker Python to
its current interpreter. It never downloads Java or changes system configuration.
Native SQL/dataframe processing is verified; pandas-on-Spark and Connect extras
are outside this profile. Installing pandas3 alongside Spark may produce Spark's
upstream compatibility warning; the Spark-only suite also passes without pandas.

The `transfer` extra (`requirements/transfer.txt`) pins the explicitly supported
local Polars → pandas Arrow-buffer transfer. Its acceptance checks are
`tests/contract/processing/test_transfers.py` and `tests/e2e/test_transfer.py`.
A clean standard-pip wheel environment runs these without borrowing development
dependencies. Native pandas workflows do not require this extra.

The `xgboost` extra pins native CPU XGBoost3.2.0 plus the sklearn preprocessing
profile (`requirements/xgboost.txt`). On the tested macOS host it requires the
command-scoped OpenMP path shown above; see [XGBoost](xgboost.md) for the runtime
requirement and configured algorithms. Linux selects the CPU-only distribution;
its native runtime has not yet been verified on a Linux host.

The `prophet` extra uses Prophet1.5.0/CmdStanPy1.3.2 and the compiled Stan model
included in the tested macOS wheel (`requirements/prophet.txt`). No sklearn,
Arrow or Spark package is needed for this profile. See [Prophet](prophet.md) for
explicit domains, native JSON persistence and platform evidence. Set a writable
`MPLCONFIGDIR` if your host disallows Matplotlib's usual user cache directory.

Native Spark ML uses `.[dev,spark_ml]` with `requirements/spark_ml.txt`, adding
NumPy without pandas/Arrow/sklearn/SciPy. Its provider-contract training and native
model lifecycle acceptance checks are documented in [Spark ML](spark-ml.md).
Integration tests share one explicitly owned local Spark fixture and scope worker
Python to the current interpreter. Remote masters/Connect are not claimed by the
local cancellation profile.


## Independent optional installation matrix

[Installation evidence](evidence/install-profiles.md) records exact target-specific
locks and native-runtime limitations. Build the current wheel, prepare each lock's
wheels with standard pip, then execute the offline matrix from a test environment:

```sh
python -m build --no-isolation
python -m pip download --only-binary=:all: --dest build/wheelhouse -r requirements/locks/pandas-py311-macos-arm64.txt
GMLDF_INSTALL_PROFILES=pandas python -m pytest tests/integration/execution/test_install_profiles.py -m integration -q
```

Omit `GMLDF_INSTALL_PROFILES` after preparing every lock to run all 21 profiles.
Each case creates its own environment, installs the explicit current wheel plus
its complete lock, runs `pip check`, and imports the declared modules in an
isolated process. It does not contact a service. PySpark wheels must be built
from the pinned source distribution if no binary wheel exists for the host;
the native Spark gates additionally require the documented Java/Maven runtime.
Tests never download missing wheels themselves. Locks apply only to the recorded
Python/OS/architecture; changing that target requires fresh evidence.
