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

Native forecasting and JSON roundtrip are implemented. Configured search,
shared forecast assessment and trusted public loading remain the next T054 slice.
Prophet's upstream pandas deprecation warnings remain visible; they are not
suppressed. Optional plotting is outside the framework's forecasting API.

Source interfaces: [Prophet quick start](https://meta.github.io/prophet/docs/quick_start.html)
and [official saving guidance](https://github.com/facebook/prophet/blob/main/docs/_docs/additional_topics.md#saving-models).
Use Prophet's native JSON serialization for persistence, as recommended there.
