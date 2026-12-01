"""Current-process local invocation and exclusive run metadata ownership."""

import hashlib
import json
import platform
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from pydantic import ValidationError

from gmldf.core.config import (
    ConfigError,
    WorkflowSpec,
    load_config,
    training_output_name,
    validate_config,
)
from gmldf.core.errors import FrameworkError
from gmldf.core.limits import apply_limits
from gmldf.core.secrets import redact
from gmldf.core.types import RunContext, RunEvent, RunIdentity, RunResult
from gmldf.data_io.local_publish import publish
from gmldf.execution.context import HostContext, bind_context
from gmldf.workflow.providers import ProviderSet
from gmldf.workflow.runner import run


def _providers(config, *, session=None) -> ProviderSet:
    providers = _data_providers(config, session=session)
    if config.tracking is not None:
        from gmldf.model_lifecycle.mlflow_tracking import MLflowTracker

        providers = replace(
            providers,
            tracker=MLflowTracker(
                config.tracking, engine=config.engine, profile=config.execution.profile
            ),
        )
    if config.registry is not None:
        if config.engine != "pandas":
            raise FrameworkError("CAPABILITY_UNSUPPORTED", path="registry.engine")
        from gmldf.model_lifecycle.mlflow_registry import MLflowRegistry

        providers = replace(providers, lifecycle=MLflowRegistry(config.registry))
    return providers


def _data_providers(config, *, session=None) -> ProviderSet:
    if config.engine == "duckdb":
        from gmldf.data_io.duckdb_csv import DuckDBCSVReader, DuckDBCSVWriter
        from gmldf.processing.duckdb import DuckDBEngine

        return ProviderSet(
            readers={"csv": DuckDBCSVReader()},
            writers={"csv": DuckDBCSVWriter()},
            processing=DuckDBEngine(),
        )
    if config.engine == "polars" and session is None:
        from gmldf.data_io.polars_csv import PolarsCSVReader, PolarsCSVWriter
        from gmldf.processing.polars import PolarsEngine

        providers = ProviderSet(
            readers={"csv": PolarsCSVReader()},
            writers={"csv": PolarsCSVWriter()},
            processing=PolarsEngine(),
        )
        if config.kind == "train" and config.ml.input_transfer.enabled:
            from gmldf.data_io.csv import PandasCSVWriter
            from gmldf.model_lifecycle import local
            from gmldf.processing.transfers import LocalTransfer

            target_writers = {"csv": PandasCSVWriter()}
            if any(
                output.dataset == training_output_name(config.ml) and output.connector == "parquet"
                for output in config.outputs
            ):
                from gmldf.data_io.parquet import PandasParquetWriter

                target_writers["parquet"] = PandasParquetWriter()
            providers = replace(
                providers,
                trainer=_trainer(config.ml),
                lifecycle=local,
                transfer=LocalTransfer(),
                output_writers={
                    output.id: target_writers[output.connector]
                    for output in config.outputs
                    if output.dataset == training_output_name(config.ml)
                    and output.connector in target_writers
                },
            )
        return providers
    if config.engine == "spark" and session is not None:
        from gmldf.data_io.databricks import DatabricksSparkReader
        from gmldf.data_io.databricks_write import DatabricksSparkWriter
        from gmldf.data_io.delta import DeltaReader, DeltaWriter
        from gmldf.processing.spark import Spark42Engine, SparkEngine

        delta_profile = any(
            spec.connector == "delta" for spec in (*config.sources, *config.outputs)
        )
        providers = ProviderSet(
            readers={
                "databricks": DatabricksSparkReader(config.connections),
                "delta": DeltaReader(),
            },
            writers={
                "databricks": DatabricksSparkWriter(config.connections),
                "delta": DeltaWriter(),
            },
            processing=Spark42Engine() if delta_profile else SparkEngine(),
        )
        if config.kind in {"train", "infer"}:
            from gmldf.automl.spark_training import SparkTrainer
            from gmldf.model_lifecycle import spark

            providers = replace(
                providers,
                lifecycle=spark,
                trainer=SparkTrainer() if config.kind == "train" else None,
            )
        return providers
    if config.engine != "pandas" or session is not None:
        raise FrameworkError("CAPABILITY_UNSUPPORTED", path="engine")
    from gmldf.data_io.csv import PandasCSVReader, PandasCSVWriter
    from gmldf.processing.pandas import PandasEngine

    readers, writers = {"csv": PandasCSVReader()}, {"csv": PandasCSVWriter()}
    if any(spec.connector == "parquet" for spec in (*config.sources, *config.outputs)):
        from gmldf.data_io.parquet import PandasParquetReader, PandasParquetWriter

        if any(source.connector == "parquet" for source in config.sources):
            readers["parquet"] = PandasParquetReader()
        if any(output.connector == "parquet" for output in config.outputs):
            writers["parquet"] = PandasParquetWriter()
    if any(spec.connector == "s3" for spec in (*config.sources, *config.outputs)):
        from gmldf.data_io.s3 import S3Reader, S3Writer

        if any(source.connector == "s3" for source in config.sources):
            readers["s3"] = S3Reader(config.connections)
        if any(output.connector == "s3" for output in config.outputs):
            writers["s3"] = S3Writer(config.connections)
    if any(spec.connector == "adls" for spec in (*config.sources, *config.outputs)):
        from gmldf.data_io.adls import ADLSReader, ADLSWriter

        if any(source.connector == "adls" for source in config.sources):
            readers["adls"] = ADLSReader(config.connections)
        if any(output.connector == "adls" for output in config.outputs):
            writers["adls"] = ADLSWriter(config.connections)
    if any(spec.connector == "gcs" for spec in (*config.sources, *config.outputs)):
        from gmldf.data_io.gcs import GCSReader, GCSWriter

        if any(source.connector == "gcs" for source in config.sources):
            readers["gcs"] = GCSReader(config.connections)
        if any(output.connector == "gcs" for output in config.outputs):
            writers["gcs"] = GCSWriter(config.connections)
    if any(source.connector == "sqlserver" for source in config.sources):
        from gmldf.data_io.sqlserver import SQLServerReader

        readers["sqlserver"] = SQLServerReader(config.connections)
    if any(output.connector == "sqlserver" for output in config.outputs):
        from gmldf.data_io.sqlserver_write import SQLServerWriter

        writers["sqlserver"] = SQLServerWriter(config.connections)
    if any(source.connector == "oracle" for source in config.sources):
        from gmldf.data_io.oracle import OracleReader

        readers["oracle"] = OracleReader(config.connections)
    if any(output.connector == "oracle" for output in config.outputs):
        from gmldf.data_io.oracle_write import OracleWriter

        writers["oracle"] = OracleWriter(config.connections)
    if any(output.connector == "snowflake" for output in config.outputs):
        from gmldf.data_io.snowflake_write import SnowflakeWriter

        writers["snowflake"] = SnowflakeWriter(config.connections)
    if any(source.connector == "snowflake" for source in config.sources):
        from gmldf.data_io.snowflake import SnowflakeReader

        readers["snowflake"] = SnowflakeReader(config.connections)
    if any(source.connector == "databricks" for source in config.sources):
        from gmldf.data_io.databricks import DatabricksSQLReader

        readers["databricks"] = DatabricksSQLReader(config.connections)
    trainer, lifecycle = None, None
    if config.kind in {"train", "infer"}:
        from gmldf.model_lifecycle import local

        lifecycle = local
        if config.kind == "train":
            trainer = _trainer(config.ml)
    return ProviderSet(
        readers=readers,
        writers=writers,
        processing=PandasEngine(),
        trainer=trainer,
        lifecycle=lifecycle,
    )


def _trainer(spec):
    if spec.task == "classification":
        from gmldf.automl.classification_training import ClassificationTrainer

        return ClassificationTrainer()
    if spec.task == "clustering":
        from gmldf.automl.clustering_training import ClusteringTrainer

        return ClusteringTrainer()
    if spec.task == "regression":
        from gmldf.automl.regression_training import RegressionTrainer

        return RegressionTrainer()
    if spec.task == "forecasting":
        from gmldf.automl.local import LocalForecastTrainer

        return LocalForecastTrainer()
    raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.task")


def run_local(
    config_path: Path,
    *,
    profile: str | None = None,
    run_id: str,
    output_dir: Path,
    trusted_artifact_roots: Sequence[Path] = (),
    allow_pickle: bool = False,
    event_recorder: Callable[[RunEvent], None] | None = None,
    entry_point: str = "python",
    cancelled: Callable[[], bool] | None = None,
) -> RunResult:
    if type(allow_pickle) is not bool:
        raise ConfigError("allow_pickle", "boolean_required")
    if not isinstance(trusted_artifact_roots, Sequence) or any(
        not isinstance(root, Path) for root in trusted_artifact_roots
    ):
        raise ConfigError("trusted_artifact_roots", "path_sequence_required")
    return invoke(
        config_path,
        HostContext(
            profile=profile,
            run_id=run_id,
            output_dir=Path(output_dir),
            trusted_artifact_roots=tuple(trusted_artifact_roots),
            allow_pickle=allow_pickle,
            event_recorder=event_recorder,
            cancelled=cancelled,
        ),
        entry_point=entry_point,
    )


def invoke(config_input, host: HostContext, *, entry_point: str = "python") -> RunResult:
    if not isinstance(host, HostContext):
        raise ConfigError("context", "host_context_required")
    profile, run_id, output_dir = host.profile, host.run_id, host.output_dir
    trusted_artifact_roots, allow_pickle = host.trusted_artifact_roots, host.allow_pickle
    event_recorder = host.event_recorder
    if isinstance(config_input, (str, Path)):
        config_path = Path(config_input).absolute()
        config = load_config(config_path).model_dump(exclude_unset=True)
        base_dir = config_path.parent
    elif isinstance(config_input, (Mapping, WorkflowSpec)):
        values = (
            config_input.model_dump(exclude_unset=True)
            if isinstance(config_input, WorkflowSpec)
            else config_input
        )
        config = validate_config(values).model_dump(exclude_unset=True)
        base_dir = host.base_dir.absolute()
    else:
        raise ConfigError("document", "mapping_or_path_required")
    if profile is not None:
        config["execution"]["profile"] = profile
    for collection in ("sources", "outputs"):
        for index, spec in enumerate(config[collection]):
            location = spec.get("location")
            if location is not None:
                try:
                    uri = urlsplit(location)
                except ValueError as cause:
                    raise ConfigError(
                        f"{collection}.{index}.location", "invalid_location"
                    ) from cause
                if not uri.scheme:
                    spec["location"] = str((base_dir / location).absolute())
                elif (
                    uri.scheme == "file"
                    and uri.netloc in {"", "localhost"}
                    and not uri.query
                    and not uri.fragment
                ):
                    path = Path(unquote(uri.path))
                    if not path.is_absolute():
                        spec["location"] = (base_dir / path).absolute().as_uri()
    workflow = validate_config(config)
    providers = replace(_providers(workflow, session=host.engine_session), policy=host.policy)
    selected = (
        *providers.readers.values(),
        *providers.writers.values(),
        *providers.output_writers.values(),
        providers.processing,
    )
    selected += tuple(
        provider
        for provider in (
            providers.trainer,
            providers.lifecycle,
            providers.transfer,
            providers.tracker,
        )
        if provider is not None
    )
    root = (base_dir / output_dir).absolute()
    digest = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(redact(config), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    try:
        identity = RunIdentity(
            run_id=run_id,
            attempt_id="attempt_" + uuid4().hex,
            config_digest=digest,
            code_version=version("gmldf"),
            environment={
                "python": platform.python_version(),
                "platform": platform.platform(),
                "pydantic": version("pydantic"),
                "PyYAML": version("PyYAML"),
            },
        )
    except ValidationError as cause:
        raise ConfigError("run_id", "invalid_run_id") from cause
    folder = root / identity.run_id
    context = RunContext(
        identity=identity,
        entry_point=entry_point,
        event_recorder=event_recorder,
        artifact_root=folder.as_uri(),
        trusted_artifact_roots=[
            (base_dir / root).absolute().as_uri() for root in trusted_artifact_roots
        ],
        allowed_capabilities=[
            capability.id for provider in selected for capability in provider.capabilities
        ]
        + (["local_pickle_load"] if allow_pickle else []),
    )
    context = bind_context(context, host, engine=workflow.engine)
    context = apply_limits(context, workflow.execution)
    capabilities = providers.validate(
        workflow, context.model_copy(update={"cancelled": None, "deadline": None})
    )
    environment = dict(identity.environment)
    for capability in capabilities:
        environment.update({package: version(package) for package in capability.dependencies})
    identity = identity.model_copy(update={"environment": environment})
    context = context.model_copy(update={"identity": identity})
    reserved = {
        (folder / name).resolve() for name in ("identity.json", "result.json", "events.jsonl")
    }
    for collection in ("sources", "outputs"):
        for index, spec in enumerate(getattr(workflow, collection)):
            if spec.location is not None:
                uri = urlsplit(spec.location)
                path = Path(unquote(uri.path)) if uri.scheme == "file" else Path(spec.location)
                if path.resolve() in reserved:
                    raise ConfigError(f"{collection}.{index}.location", "reserved_run_metadata")
    try:
        root.mkdir(parents=True, exist_ok=True)
        folder.mkdir()
    except FileExistsError as cause:
        raise ConfigError("run_id", "run_already_reserved") from cause
    except OSError as cause:
        raise FrameworkError("OUTPUT_INCOMPLETE", path="output_dir") from cause

    def persist(name, content):
        publish(
            folder / name,
            output_id="run_metadata",
            writer=lambda path: path.write_text(content, encoding="utf-8"),
        )

    with ExitStack() as resources:
        if workflow.engine == "duckdb":
            import duckdb

            session = context.engine_session
            if session is None:
                session = resources.enter_context(
                    duckdb.connect(config={"enable_external_access": False})
                )
            else:
                session = resources.enter_context(session.cursor())
            environment = {
                **identity.environment,
                "duckdb_timezone": session.sql("SELECT current_setting('TimeZone')").fetchall()[0][
                    0
                ],
            }
            identity = RunIdentity.model_validate(
                {**identity.model_dump(), "environment": environment}
            )
            context = context.model_copy(update={"identity": identity, "engine_session": session})
        persist("identity.json", identity.model_dump_json(indent=2) + "\n")
        with (folder / "events.jsonl").open("x", encoding="utf-8") as stream:

            def record(event):
                stream.write(event.model_dump_json() + "\n")
                stream.flush()
                if event_recorder is not None:
                    return event_recorder(event)

            context = context.model_copy(update={"event_recorder": record})
            result = run(workflow, context, providers)
    persist("result.json", result.model_dump_json(indent=2) + "\n")
    return result


def exit_code(result: RunResult) -> int:
    if result.status == "failed" and all(
        error.code in {"CONFIG_INVALID", "CAPABILITY_UNSUPPORTED", "POLICY_DENIED"}
        for error in result.errors
    ):
        return 2
    return {"succeeded": 0, "failed": 1, "cancelled": 130}.get(result.status, 1)
