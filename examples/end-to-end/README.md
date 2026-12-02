# End-to-end local walkthroughs

These examples exercise the installed `gmldf` library through its public Python
API. Run the script from a source checkout, using the interpreter where the
selected extras are installed. All inputs are synthetic. No cloud credentials,
database, MLflow server or infrastructure deployment is required.

## Run one scenario

From the repository root:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sklearn]'
python examples/end-to-end/run.py --scenario classification --output-dir runs/classification-demo
```

For this classification scenario the script:

1. Creates a new workspace and copies the checked-in YAML/CSV recipe into it.
2. Reads the explicitly typed features and labels through the CSV provider.
3. Fits preprocessing within each training population and evaluates only the
   listed dummy/logistic candidates under the configured trial/time limits.
4. Selects by validation accuracy, fits the evaluated pipeline, assesses untouched
   test rows, writes test predictions and saves an immutable model bundle.
5. Writes that returned model URI into the copied inference YAML.
6. Loads the model under a trust policy restricted to this new training run,
   then predicts the supplied feature-only rows without fitting again.
7. Writes new-row predictions and a JSON summary containing model identity and
   the original assessment.

The example explicitly allows executable pickle loading only from its own freshly
created synthetic training-run directory. This is a demonstration policy, not a
recommendation to approve arbitrary downloaded models.

## Available scenarios

| `--scenario` | Extra(s) | Explicit engine / candidate list | Outputs |
|---|---|---|---|
| `data` | `pandas` | pandas select/cast/sort | `runs/result.csv` |
| `data-polars` | `polars` | Native Polars select/cast/sort | `runs/result.csv` |
| `data-duckdb` | `duckdb` | Native DuckDB select/cast/sort | `runs/result.csv` |
| `classification` | `sklearn` | pandas; dummy classifier and logistic regression, two C values | `test-predictions.csv`, `predictions.csv` |
| `regression` | `sklearn` | pandas; dummy regressor and Ridge, two alpha values | `test-predictions.csv`, `predictions.csv` |
| `clustering` | `sklearn` | pandas; KMeans with two cluster-count values | `native-rows.csv`, `assignments.csv`, `predictions.csv` |
| `forecasting` | `arima` | pandas; naive last-value and two ARIMA order choices | `test-predictions.csv`, `future-predictions.csv` |
| `all` | `sklearn,arima,polars,duckdb` | All seven scenarios above, each in its own directory | Combined `summary.json` plus all scenario outputs |

Select `data` to demonstrate the data framework independently of ML dependencies.
Selecting `all` does not search installed algorithms or try every backend: it
runs this fixed list of seven recipes, with engine/candidates still taken from
each YAML file. Spark/Delta and managed-host examples require separate profiles.

```sh
python -m pip install -e '.[sklearn,arima,polars,duckdb]'
python examples/end-to-end/run.py --scenario all --output-dir runs/full-demo
```

## Inputs and interpretation

The classification/regression fixtures have explicit numeric and categorical
features and deterministic small holdouts. Inference includes an unseen category;
the recipe intentionally sets `unknown_categories: ignore`.

Clustering preserves a stable record-ID column. It selects KMeans with a bounded
held-out silhouette assessment, writes evaluated assignments for the supplied
rows, and predicts new rows. Its assessment is a selection-cohort score, not an
untouched supervised test score; `test_score` is null.

Forecasting generates 731 daily records and 28 explicit future dates. Validation
selects naive/ARIMA candidates with minimized MAE. The default evaluated model is
fitted through 2024-12-03; inference starts on 2024-12-04. The future dates follow
that saved artifact's origin, rather than assuming a fit through all available
input dates. See [forecasting](../../docs/forecasting.md) for exact split windows,
CSV/Parquet parity and distinct full-data-refit origins.

The three data scenarios write the same typed/sorted values:

```csv
record_id,amount
a,1.25
b,2.5
c,NULL
```

Synthetic scores demonstrate the configured workflow; they are not a production
accuracy target or evidence of customer-data suitability.

## Output layout

For `--scenario classification --output-dir runs/classification-demo`:

```text
runs/classification-demo/
  summary.json
  classification/
    input.csv
    features.csv
    workflow.yaml
    inference.yaml             # returned immutable model URI is already inserted
    test-predictions.csv
    predictions.csv
    runs/
      train/
        identity.json
        result.json
        events.jsonl
        ...                    # immutable model bundle referenced by the result
      infer/
        identity.json
        result.json
        events.jsonl
```

The final summary maps scenario names to `status`, workspace path and, for ML,
`model` and `assessment`. Full trial parameters, scores, defaults, fitted-pipeline
identity and write receipts remain in each training `result.json`; the summary
does not duplicate business rows or native model handles.

## Fresh workspaces and failures

`--output-dir` must not already exist, even if empty. Use another directory for
a second run. The script never deletes or replaces a previous workspace and
never changes the original recipe files.

If a provider/preflight/stage fails, the script exits nonzero. It preserves the
new workspace and any available run evidence for inspection; it does not retry
writes or publish a successful aggregate summary. In an `all` run, earlier
completed scenarios may already have durable outputs. Use the retained
`runs/<id>/result.json` and receipts to understand the state.

The script does not catch or disguise missing extras. Install only the selected
profile in the same interpreter. Different Java/native/backend profiles still
need their separate documented prerequisites.

## Use the configs directly

After the walkthrough, inspect/edit its copied configs to understand the public
schema. For independent customization, start with a new copy of the relevant
recipe directory and fresh output destinations. Use the same CLI for validation,
training or inference:

```sh
python -m gmldf validate --config examples/classification/workflow.yaml
python -m gmldf --help
python -m gmldf run --help
```

Direct CLI run/inference commands, explicit artifact trust and output-relative
paths are explained in the [main README](../../README.md#python-and-cli-usage).
To use your own data, update the declared columns, input paths, features/target,
preprocessing, split, candidate list, metric, limits and outputs together.
Changing the engine alone does not establish another provider combination.

Verification:

```sh
python -m pytest tests/e2e/test_end_to_end_examples.py -q
```
