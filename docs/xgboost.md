# CPU XGBoost profile

The optional `xgboost` extra pins the native 3.2.0 Booster API and the existing
sklearn fitted-preprocessing profile. Constraints are in `requirements/xgboost.txt`.
The Linux dependency uses the CPU-only distribution. GPU, Spark-distributed and
active multi-rank communicator modes are unsupported by this local CPU profile.

The tested host is CPython3.11.18/macOS arm64. Native XGBoost also needs a compatible
OpenMP runtime. The development checks use the OpenMP library already bundled
with the pinned sklearn wheel, through a command-scoped environment setting:

```sh
DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.11/site-packages/sklearn/.dylibs" \
  .venv/bin/python -m pytest tests/contract/automl/test_xgboost.py -q
```

For an independently installed environment, use that environment's own compatible
OpenMP directory. The library does not install system libraries or change the
caller's environment. A missing native runtime returns a safe capability error.
Linux/other platform runtime evidence is tracked separately.

The candidate profile fixes histogram trees, CPU execution and one native thread.
It validates finite tree/round/learning-rate/sampling/regularization parameters.
Classification explicitly maps homogeneous string/integer labels to native codes
and returns the original class order. Native float32 softmax rounding residuals
are normalized only after finite/range/sum checks. Regression returns finite
float64 predictions. Both models retain their fold-fitted preprocessing.

List `xgboost.classifier` or `xgboost.regressor` in `ml.algorithms` in the existing
classification/regression recipes. Default v1 choices are 100 rounds, depth3/6,
learning rate0.05/0.1, and fixed full sampling/default regularization. Override
these with `parameters` and finite `search_space` lists, just like sklearn models.
Only listed algorithms run. The shared runner enforces trial/time/cancellation
limits, fits preprocessing on each training population, selects by validation,
and assesses the selected model once on untouched test rows. Optional full-data
refit returns a distinct artifact and preserves the evaluated report.

For example, replace the recipe's algorithms with:

```yaml
algorithms:
  - name: xgboost.classifier
    parameters:
      n_estimators: 30
      max_depth: 3
    search_space:
      learning_rate: [0.1, 0.2]
```

Trusted inference requires an approved artifact root and explicit pickle-loading
permission. Native CPU Booster state, dependency versions, class mapping, selected
parameters, seed, fit population and fitted preprocessing are validated before
returning the loaded pipeline. Inference never calls a fit method.

Acceptance: `tests/contract/automl/test_xgboost.py`,
`tests/contract/model_lifecycle/test_xgboost_roundtrip.py`, and
`tests/e2e/test_xgboost_recipe.py`.
