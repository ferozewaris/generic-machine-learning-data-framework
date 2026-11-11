# Local forecasting trainer

`gmldf.automl.local.LocalForecastTrainer` now implements the
training provider contract for configured local pandas naive/ARIMA forecasting.
It composes the existing search, untouched assessment, immutable publication and
optional full-data refit. Workflow and local CLI coordination use these same provider contracts. Other
requested first-release task/backend profiles remain in the agreed backlog.

```python
from gmldf.automl.local import LocalForecastTrainer
from gmldf.model_lifecycle import local as store

trainer = LocalForecastTrainer()
trainer.validate(ml_spec, context)
store.validate_save(context)
training_context = context.model_copy(update={"artifact_saver": store.save})
result = trainer.train(dataset, ml_spec, training_context)
```

The caller supplies a bound pandas `DatasetRef`, explicit `MLSpec`, and context
with the selected fit/save capabilities. Preflight validates all configured
algorithm domains, metric, features, time/target/frequency and cutoff/horizon
semantics before business data access. Worker support is probed without fitting.
Training requires an explicit saver callback before search; no default fake or
unlisted candidate is supplied. The trainer does not import lifecycle providers.

One training budget covers preparation, search, assessment, native serialization,
publication and optional refit. The returned core `TrainingResult` selects the
evaluated artifact by default or the distinct refit artifact when requested.
Evaluation scores and test predictions retain evaluated-artifact identity.
See [tuning](tuning.md), [refit](refit.md), and [training limits](training-limits.md).

`TrainingFailure` exposes a safe `error`, known `trials`, and optional `completed`
result containing durable artifacts. A late refit publication stop can retain
both artifacts. `cancelled` is true only for confirmed cancellation, not deadline
expiry or arbitrary execution errors. Partial search evidence is retained without
claiming an assessed model. Failures never become a successful fallback result.

The naive path does not import unlisted statsmodels, sklearn, XGBoost, Prophet,
PySpark or MLflow backends, as checked in a fresh interpreter. Compatibility
still requires the declared pinned local dependency/runtime profile.

```sh
.venv/bin/python -m pytest tests/contract/automl/test_trainer.py tests/unit/automl/test_forecast_data.py -q
```
