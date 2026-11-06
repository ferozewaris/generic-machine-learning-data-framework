"""Serialize fitted forecast adapters without importing artifact orchestration."""

import hashlib
import pickle

from gmldf.automl.candidates.arima import ArimaModel
from gmldf.automl.candidates.naive import NaiveModel
from gmldf.automl.candidates.profiles import runtime_dependencies
from gmldf.core.errors import FrameworkError
from gmldf.core.types import CandidateRecord, PipelinePayload


def serialize_pipeline(
    model, selected: CandidateRecord, dependencies: dict[str, str]
) -> PipelinePayload:
    if selected.algorithm == "naive.last" and type(model) is NaiveModel:
        content = model.model_dump_json().encode()
        format = "gmldf.naive.last.json.v1"
    elif selected.algorithm == "statsmodels.arima" and type(model) is ArimaModel:
        if model.results is None or model.parameters.model_dump(mode="json") != selected.parameters:
            raise FrameworkError("DATA_INVALID", path="ml.model")
        content = pickle.dumps(model, protocol=5)
        format = "gmldf.statsmodels.arima.pickle.v1"
    else:
        raise FrameworkError("DATA_INVALID", path="ml.model")
    return PipelinePayload(
        task="forecasting",
        format=format,
        selected_trial_id=selected.trial_id,
        dependencies={**dependencies, **runtime_dependencies()},
        preprocessing=[],
        checksum="sha256:" + hashlib.sha256(content).hexdigest(),
    ).with_content(content)
