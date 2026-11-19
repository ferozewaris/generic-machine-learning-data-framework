# Native Prophet profile

The `prophet` extra pins Prophet1.5.0 and its tested CmdStanPy1.3.2/runtime
profile; constraints are in `requirements/prophet.txt`. The native arm64 wheel
includes its compiled Stan model. No compiler or system installation was needed
for the tested CPython3.11.18/macOS host. Other platforms need separate evidence.

The adapter explicitly maps configured timestamp/target columns to `ds`/`y`.
It validates a regular UTC lattice, removes timezone metadata only at Prophet's
native boundary, and returns exact future UTC timestamps at the declared
frequency. Fits consume only the supplied training population. Supported growth
is linear/flat; seasonalities use explicit Fourier orders0..20 (zero disables).
Automatic seasonality, logistic capacity, holidays, regressors, MCMC, custom
Stan backends, and grouped settings are rejected. Native fitting uses bounded
L-BFGS iterations with no Newton fallback; nonzero native errors fail the fit.

Configure `name: prophet` in `ml.algorithms`. Versioned v1 defaults explicitly
select linear growth,25 changepoints over the first80% of training rows,
changepoint prior choices0.01/0.05/0.1, seasonality prior10, additive mode,
all seasonalities disabled, and1000 maximum optimizer iterations. Fixed
`parameters` and finite `search_space` lists override these values.

The shared forecasting runner applies trial/time/cancellation bounds to owned
worker process groups (including the Stan subprocess). It ranks validation MAE,
refits the selected configuration on train+validation, and assesses untouched
test rows once. Optional full-data refit uses a separate artifact and origin.
Tiny numerical priors that cause a native optimization error produce failed
trial evidence, never a successful fitted model.

The `gmldf.prophet.json.v1` artifact uses native Prophet JSON with explicit
microsecond time-field precision. Trusted loading checks parameters, seed,
training population/lattice/origin, dependency versions and native fitted state.
It needs an approved artifact root; JSON does not require pickle permission.
Inference consumes exact future timestamps and never fits. Python/CLI acceptance
reuses the generic forecasting recipe; change its algorithm list to Prophet.

Acceptance: `tests/contract/automl/test_prophet.py` and
`tests/e2e/test_prophet_recipe.py`.
Prophet's upstream pandas deprecation warnings remain visible; they are not
suppressed. Optional plotting is outside the framework's forecasting API.

Source interfaces: [Prophet quick start](https://meta.github.io/prophet/docs/quick_start.html)
and [official saving guidance](https://github.com/facebook/prophet/blob/main/docs/_docs/additional_topics.md#saving-models).
Use Prophet's native JSON serialization for persistence, as recommended there.
