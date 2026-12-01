# Optional full-data forecast refit

`ml.refit_on_all_data` defaults to false. After selection, untouched test
assessment and evaluated-artifact publication, call
`gmldf.automl.refit.refit_forecast(dataset, ml_spec, evaluated_result, context,
budget=the_same_budget)`.

With the flag false, this phase returns the same evaluated `TrainingResult`
without accessing the dataset, fitting or publishing again. An expired or
cancelled overall run still fails visibly. With the flag true, the local naive
or ARIMA profile verifies the selected configuration, fit/source/split identity,
pipeline intent, metric and capabilities before fitting. It neither searches
again nor introduces another algorithm.

One owned worker fits that configuration on every eligible row supplied to this
training run: train, validation and test windows combined. This forecasting
profile requires the supplied data to end at the explicit test cutoff. It fetches
no future data and preserves the existing timestamp validation rules. The new
complete pipeline is published under a distinct immutable model reference.

The returned result preserves `evaluated_model`, `evaluated_fit`, `assessment`,
trial/domain records and the original evaluated test predictions. Its `model`
selects the new `refit_model`, with its own `refit_fit` dataset/source identity,
row count and actual cutoff. Scores continue to identify the evaluated artifact;
no test performance is claimed for the model fitted on the test window.

`refit_fit_count` records one fit, separately from candidate and assessment fits.
`refit_duration_seconds` measures this phase's validation, owned fitting and
native serialization before bundle publication. An atomic bundle cannot contain
its own final publication duration. No extra scoring or evaluation is performed.

The caller passes the original `TrainingBudget` and context. Context/allowance
substitution rejects, consumed time is retained, and deadline/cancellation stops
and reaps an active owned worker. Publication checks the same budget before and
after the saver callback. Failed requested refits never become successful
fallbacks to the evaluated model. The completed evaluated result remains in
`TrainingStopped.evaluated_result` or `TrainingFailed.evaluated_result`. If refit
publication completed before a late stop/monitor error, that result includes both
known immutable artifacts. Partial native fits are not presented as model outputs.

Public model loading selects each artifact's own cutoff. Ordinary inference
never refits. The end-to-end provider test reads real CSV data and config, runs
selection/assessment/optional refit, writes original test predictions and loads
the selected model for future predictions. Complete CLI training coordination
remains T020; these APIs do not provision hosts or launch remote jobs.

```sh
.venv/bin/python -m pytest tests/contract/automl/test_refit.py tests/e2e/test_refit_pipeline.py -q
```
