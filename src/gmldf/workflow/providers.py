"""Provider composition; execution adapters select concrete implementations."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from gmldf.automl.base import Trainer
from gmldf.core.capabilities import Capability, CapabilityRegistry, preflight
from gmldf.core.config import ConfigError, Connector, WorkflowSpec
from gmldf.core.errors import FrameworkError
from gmldf.core.policy import Policy
from gmldf.core.types import RunContext
from gmldf.data_io.base import Reader, Writer
from gmldf.model_lifecycle.base import ExperimentTracker, ModelLifecycle
from gmldf.processing.base import DatasetTransfer, ProcessingEngine


@dataclass(frozen=True)
class ProviderSet:
    readers: Mapping[Connector, Reader]
    writers: Mapping[Connector, Writer]
    processing: ProcessingEngine
    policy: Policy = field(default_factory=Policy)
    trainer: Trainer | None = None
    lifecycle: ModelLifecycle | None = None
    transfer: DatasetTransfer | None = None
    output_writers: Mapping[str, Writer] = field(default_factory=dict)
    tracker: ExperimentTracker | None = None

    def __post_init__(self):
        object.__setattr__(self, "readers", MappingProxyType(dict(self.readers)))
        object.__setattr__(self, "writers", MappingProxyType(dict(self.writers)))
        object.__setattr__(self, "output_writers", MappingProxyType(dict(self.output_writers)))

    def writer_for(self, output):
        if output.id in self.output_writers:
            return self.output_writers[output.id]
        return self.writers[output.connector]

    def validate(self, config: WorkflowSpec, context: RunContext) -> tuple[Capability, ...]:
        for collection, mapping in (("sources", self.readers), ("outputs", self.writers)):
            for index, spec in enumerate(getattr(config, collection)):
                if spec.connector not in mapping and not (
                    collection == "outputs" and spec.id in self.output_writers
                ):
                    raise FrameworkError(
                        "CAPABILITY_UNSUPPORTED", path=f"{collection}.{index}.connector"
                    )
        active = [
            *self.readers.values(),
            *self.writers.values(),
            *self.output_writers.values(),
            self.processing,
        ]
        transfer = (
            config.ml.input_transfer
            if config.ml is not None and config.ml.input_transfer.enabled
            else None
        )
        if transfer is not None:
            if self.transfer is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="ml.input_transfer")
            active.append(self.transfer)
        if config.kind in {"train", "infer"}:
            if config.input_dataset is None:
                raise ConfigError("input_dataset", "required_for_ml_workflow")
            if config.kind == "train" and self.trainer is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="providers.trainer")
            if self.lifecycle is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="providers.lifecycle")
            active.append(self.lifecycle)
            if config.kind == "train":
                active.append(self.trainer)
        if config.tracking is not None:
            if self.tracker is None:
                raise FrameworkError("CAPABILITY_UNSUPPORTED", path="providers.tracker")
            active.append(self.tracker)
        providers = {id(provider): provider for provider in active}
        try:
            registry = CapabilityRegistry(
                capability
                for provider in providers.values()
                for capability in provider.capabilities
            )
        except ValueError as cause:
            raise FrameworkError("CONFIG_INVALID", path="providers") from cause
        selected = preflight(config, context, registry, self.policy)
        if config.tracking is not None:
            self.tracker.validate(context)
        if transfer is not None:
            self.transfer.validate(transfer, context)
        if config.kind == "train":
            self.trainer.validate(config.ml, context)
            self.lifecycle.validate_save(context)
        elif config.kind == "infer":
            self.lifecycle.validate_load(config.model, context)
        for source in config.sources:
            self.readers[source.connector].validate(source, context)
        for step in config.steps:
            self.processing.validate_step(step, context)
        for output in config.outputs:
            self.writer_for(output).validate(output, context)
        return selected
