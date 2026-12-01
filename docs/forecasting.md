# Local forecasting recipe

This recipe exercises the generic library with synthetic data. It does not define
a business-specific release or replace the other agreed engines/tasks/connectors.
The verified local profile uses pandas, explicitly listed naive/ARIMA candidates,
MAE, bounded search, immutable bundles, and batch inference.

From the checkout, install the selected profiles and generate fresh inputs:

```sh
python -m pip install '.[arima,parquet]'
python examples/forecasting/generate.py --parquet
python -m gmldf run --config examples/forecasting/workflow.yaml --run-id forecast-csv --output-dir runs
```

The generator creates731 daily values from2023-01-01 through2024-12-31 using
`(500 + i + 50 * (i % 7)) / 5` for zero-based day index `i`. It also creates28-date
future feature files for both artifact origins. CSV generation uses the standard
library; `--parquet` additionally uses the selected PyArrow profile. Files are
created exclusively: use a fresh directory for regeneration, rather than replacing
existing inputs. No customer data or BizInsights source is used.

Paths resolve against the config directory. The command above writes
`examples/forecasting/test-predictions.csv` and reserves
`examples/forecasting/runs/forecast-csv/` for identity, result, and model bundles.
Business outputs default to no replacement; use fresh output locations and run IDs
for another invocation. Multiple destinations remain independent commits.

The training config explicitly selects pandas, forecasting, the `prepared` input,
`naive.last` plus `statsmodels.arima`, minimized MAE, seed42, three trials and a
120-second training budget. ARIMA's order domain is overridden to two choices;
remaining parameters use recorded versioned library defaults. The baseline is
included because it is listed. No installed algorithm is added automatically.

The fixture partitions are675 training rows through2024-11-05,28 validation rows
fromNovember6 throughDecember3, and28 untouched test rows fromDecember4 through31.
Selection uses validation MAE; the evaluated pipeline fits703 train+validation
rows, then forecasts the test dates. Test MAE is independently recomputable as
`sum(abs(actual - prediction)) / 28` using the final28 input targets and the saved
prediction rows. The naive validation score can independently be recomputed by
repeating the November5 target across the28 validation dates.

| Saved evidence | Location |
|---|---|
| Candidate leaderboard records, including the listed baseline | `runs/<id>/result.json` → `trials`; identical records in bundle `trials.json` |
| Selected trial and resolved domains | `training.pipeline.selected_trial_id` and `training.resolved_search` |
| Validation/test MAE and evaluated identity | `training.assessment`; bundle `metrics.json` |
| Config/runtime, signatures, fit origins and immutable bundle version | `identity.json`, `result.json`, bundle `manifest.json` |
| Complete fitted native pipeline | bundle `pipeline.bin` |
| Untouched test predictions | configured `test-predictions.csv` or `.parquet` |

Leaderboard records retain trial order; rank successful finite scores ascending
for this explicit minimized metric, retaining configured order on ties. Failed
trials remain visible. The selected trial ID binds the stored pipeline to its
validation evidence. A failed required stage/output cannot become a successful
fallback result.

For inference, copy `training.model.uri` from the saved result into `model.uri`
in `examples/forecasting/inference.yaml`, then run:

```sh
python -m gmldf run --config examples/forecasting/inference.yaml --run-id future-csv --output-dir runs --trusted-artifact-root runs/forecast-csv --allow-pickle
```

The trust root is relative to the config directory. Approve only the model folder
you intend to read. ARIMA requires the separate executable-serialization flag;
omit it when selecting a JSON naive model. The output root grants no read trust.
Inference resolves the chosen bundle once to a version/checksum, validates its
stored feature signature against the supplied batch, and never fits again. The
input's28 explicit dates determine the requested horizon and must follow that
artifact's actual cutoff/frequency. A checksum is not model approval.

The default model is evaluated, with a December3 cutoff; its inference config
uses `generated/future-evaluated.csv`. To request a full-data model, set
`ml.refit_on_all_data: true` in the training config and choose fresh outputs/run ID.
The returned distinct refit fits731 rows throughDecember31. Both model references
remain in the result, and the original assessment still identifies the evaluated
model. Choose the returned refit URI and `generated/future-refit.csv` for inference
fromJanuary1,2025. These are config changes; library source remains unchanged.

`workflow-parquet.yaml` and `inference-parquet.yaml` provide the same path with
explicit Parquet sources/sinks. Use corresponding `.parquet` future features,
model URI, trust root and fresh run IDs. Source nullability remains preserved;
feature validation refines only observed batch metadata before strict prediction.
The acceptance test compares CSV/Parquet validation scores, test MAE and both
prediction sets within1e-6 relative/absolute tolerance, for both return policies.

```sh
.venv/bin/python -m pytest tests/e2e/test_forecasting.py -q
```

This proves the documented pinned local combination. Other task/backend profiles
and local Delta have their own compatibility evidence; cloud/database outputs and external hosts remain unverified.
