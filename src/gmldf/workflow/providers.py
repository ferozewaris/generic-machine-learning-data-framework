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
from gmldf.model_lifecycle.base import ModelLifecycle
from gmldf.processing.base import ProcessingEngine


@dataclass(frozen=True)
class ProviderSet:
    readers: Mapping[Connector, Reader]
    writers: Mapping[Connector, Writer]
    processing: ProcessingEngine
    policy: Policy = field(default_factory=Policy)
    trainer: Trainer | None = None
    lifecycle: ModelLifecycle | None = None

    def __post_init__(self):
        object.__setattr__(self, "readers", MappingProxyType(dict(self.readers)))
        object.__setattr__(self, "writers", MappingProxyType(dict(self.writers)))

    def validate(self, config: WorkflowSpec, context: RunContext) -> tuple[Capability, ...]:
        for collection, mapping in (("sources", self.readers), ("outputs", self.writers)):
            for index, spec in enumerate(getattr(config, collection)):
                if spec.connector not in mapping:
                    raise FrameworkError(
                        "CAPABILITY_UNSUPPORTED", path=f"{collection}.{index}.connector"
                    )
        active = [*self.readers.values(), *self.writers.values(), self.processing]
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
            self.writers[output.connector].validate(output, context)
        return selected
