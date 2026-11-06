# Versioned tuning domains

`gmldf.automl.default_spaces.resolve_search(ml_spec)` resolves finite domains
offline and returns core `SearchDomain` records in configured algorithm order.
It accesses no dataset, fits no model, and discovers no installed algorithms.
The current profiles are forecasting with MAE: `naive.last` and
`statsmodels.arima`. Further first-release candidate profiles are pending their
implementations. Actual fitting additionally requires compatible engine, host,
policy and dependency declarations.

Each `domain` maps a parameter name to an ordered nonempty list of choices.
An order tuple is one choice, so ARIMA orders need a nested list:

```yaml
task: forecasting
algorithms:
  - name: statsmodels.arima
    parameters:
      trend: t
      maxiter: 100
    search_space:
      order: [[1, 1, 0], [0, 1, 1]]
evaluation:
  metric: mae
tuning:
  max_trials: 8
  timeout_seconds: 30
  seed: 42
```

This fragment describes ML intent; time/target columns, frequency, horizon and
split are additionally needed for a real forecast evaluation. The internal finite search described below accepts the complete forecast intent;
CLI training is still pending T020.

`parameters` fixes values as singleton domains. `search_space` overrides only
named supported domains; omitted keys keep defaults. A key cannot occur in both
sections: contradictory fixed/search intent rejects rather than ignoring one.
Unknown keys, duplicate algorithms/choices, empty or non-list choices, invalid
types/ranges, incompatible trend/order combinations, invalid task/metric direction,
and nonpositive/nonfinite tuning limits reject before any fit. Every Cartesian
combination must be valid. There are at most 128 choices per key and 4096
combinations per algorithm; oversized domains reject before expansion. Continuous
range/distribution objects are not accepted by this finite categorical profile.

| Algorithm/defaults version | Default domains |
|---|---|
| `naive.last` / `naive.last.v1` | `{}`: one parameter-free configuration |
| `statsmodels.arima` / `statsmodels.arima.v1` | `order`: `[0,0,0]`, `[1,0,0]`, `[1,1,0]`, `[0,1,1]`; `trend`: `n`; stationarity and invertibility: true; `maxiter`:100 |

ARIMA bounds and native behavior are in [forecasting-fixture.md](forecasting-fixture.md).
These are library defaults, not a global optimum or convergence guarantee. A
baseline is resolved only when explicitly listed. Result records serialize exact
resolved domains and their defaults version; changing a returned domain cannot
mutate library defaults. Defaults changes require a version change. Full training
will retain these records in `TrainingResult.resolved_search` when integrated.

The resolver validates limits but does not enforce a running fit's deadline.
Supported worker enforcement remains T018; no timeout claim is made by this API.

```sh
.venv/bin/python -m pytest tests/unit/automl/test_default_spaces.py -q
```

## Finite forecast search (T017)

`gmldf.automl.search.search_forecasts(dataset, ml_spec, context)` validates the
whole configured domain, candidate capabilities and shared forecast data before
starting a fit. It enumerates algorithms in configuration order, then each finite
Cartesian domain in recorded key/choice order. The global `max_trials` counts each
initiated configuration once, including failed fits; there are no implicit retries.
A later listed algorithm may not run if an earlier domain consumes the cap.

The internal `SearchResult` contains all initiated `CandidateRecord`s, exact
`resolved_search` records, a winning `ForecastEvaluation` or `None`, and a
`stop_reason` (`exhausted` or `trial_limit` on normal return). Only the current winning
native model is retained; losing native models are not accumulated. Every initiated
trial records resolved parameters/defaults version, seed, known fit count, duration and
known split identity, including failed trials. Unknown input source versions are
not invented. Candidate-specific execution/convergence failures remain visible;
policy, authentication, capability, configuration and shared-data errors terminate
search. No finite completed candidate means no winner.

MAE is minimized using validation targets alone. Equal scores retain configured
trial order. An installed unlisted algorithm is never fitted, and a listed
baseline may win. Test targets do not participate in selection. This result is
not yet the assessed `TrainingResult`: durable artifact identity and optional full-data refit remain later tasks.
The native assessment primitive below now performs train+validation refitting and
untouched test assessment.

Search uses the shared [training budget and owned workers](training-limits.md).
It probes worker support before dataset access, checks expiry before starting a
configuration, and terminates supported running workers on deadline/cancellation.
A caller may pass the existing `TrainingBudget` so later phases consume the same
remaining deadline. A supplied budget must originate from the same `RunContext`
object and have an initial relative allowance no longer than the ML config;
incompatible bindings reject before worker/data access. Consumed time is preserved.
Host credential/event/cancellation callbacks stay in the
parent process; the parent monitors cancellation.

`SearchStopped` carries a partial `result` with stop reason `deadline` or
`cancelled`; `SearchFailed` carries a partial result with reason `failed` and the
original safe error. Completed trial evidence and any completed validation winner
remain available in those results. Interrupted configurations remain counted and
visible with their error and known split identity. Their native fit count is
`None` when it cannot be established. Monitor callback failures are fatal;
candidate-specific native execution/convergence failures may continue to the
next listed configuration. These exceptions do not indicate a successfully
assessed training result. Durable results, optional full-data refit and CLI
integration remain later tasks.

## Native selected-model assessment (T019 in progress)

`gmldf.automl.assessment.assess_forecast(dataset, ml_spec, selection, context,
budget=shared_budget)` accepts a completed compatible search, refits only its
validation winner on train plus validation, and scores the resulting fixed
pipeline against the untouched test window. It reuses the same bound budget and
owned-worker enforcement as search. Partial/failed searches, stale domains, seeds,
split/source identities and trial counts exceeding the current cap reject.
Unversioned inputs do not gain a source snapshot guarantee.

`ForecastAssessment` preserves the original candidate's validation score and
trial fit count. Its separate fit count, actual fit row count/cutoff, input time
signature, model state, test predictions and test MAE describe the assessment
pipeline. Test-target changes cannot influence fitting, parameters or forecasts.
This native result does not yet supply the durable artifact references required
by `TrainingResult`; publishing and full-data refit remain unfinished.

```sh
.venv/bin/python -m pytest tests/contract/automl/test_refit_assessment.py tests/unit/automl/test_leakage.py -q
```
