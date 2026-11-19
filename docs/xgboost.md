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

Native adapters are implemented; configuration-driven search, trusted lifecycle
loading and complete public workflow acceptance are the next T053 slice.
