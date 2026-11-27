# Optional MLflow tracking

Install `gmldf[mlflow]` alongside the selected training extra, for example
`gmldf[sklearn,mlflow]`. This installs the pinned MLflow skinny client, not a
tracking server. Runs without tracking neither import MLflow nor contact a server.

Add an explicit training-workflow setting:

```yaml
tracking:
  provider: mlflow
  uri: http://127.0.0.1:5000
  experiment: generic-comparison
  mode: required
  timeout_seconds: 30.0
```

`mode` is mandatory: `required` fails the workflow if tracking fails;
`best_effort` preserves its business outcome and records `tracking.status:
degraded` with a safe error. Completed models/output receipts remain visible
when required tracking fails; tracking does not roll them back. Configuration,
dependency and capability/policy validation happen offline before data access.
Missing client dependencies reject in preflight even with best-effort mode.

Tracking happens after processing/training/output attempts. One parent run records
identity, code version, configuration digest, metric direction and outcome. Each
candidate has a child run with parameters, score, fit count, duration and outcome.
The parent `result.json` and child `trial.json` artifacts contain metadata and CV
fold evidence. Raw data, private dataframe/model handles and prediction values
are excluded. Native bundles remain in the configured artifact store; registry
registration is a separate explicit capability.

The result contains the parent run ID on success. The service may have accepted
partial records if a request fails or its worker is stopped; automatic retry or
exactly-once tracking is not promised. An already-cancelled workflow skips further
tracking work. A failed workflow can still record its known trial/outcome evidence.

Use credential-free HTTP(S) endpoints. Configure authentication through the
caller's MLflow SDK environment, not inline URI passwords or query tokens.
Sensitive metadata keys are redacted; external exception text is never returned.
The client uses an explicit URI and no fluent active-run/autologging state. SDK
request retry/timeout settings change only inside a bounded owned worker; the
caller’s process environment and active MLflow run are preserved. The worker
budget also honors the host deadline and cancellation. Timeout is a resource-limit
outcome; tracking can remain incomplete on the server after interruption.

For caller-supplied `ProviderSet`, provide `MLflowTracker` with matching engine and
profile, and authorize its `mlflow_tracking` capability and `track` policy operation.

The verified profile uses MLflow client/server 3.18.0 in separate environments on
CPython 3.11/macOS arm64. Both environments pass dependency checks. The shared pandas profile now pins `python-dateutil==2.9.0.post0` and
`six==1.17.0`, compatible with both Botocore and the full server's Graphene
dependency. Full-server/library co-installation also passes dependency checks;
the integration tests retain separate server/client environments. Other hosts/versions need their
own compatibility evidence.

Integration verification starts and stops an isolated localhost server:

```sh
GMLDF_TEST_MLFLOW_SERVER_PYTHON=/path/to/server-environment/bin/python \
  /path/to/client-environment/bin/python -m pytest \
  tests/integration/model_lifecycle/test_mlflow_tracking.py -m integration -q
```

The server environment needs `mlflow==3.18.0`. The client environment needs
`gmldf[sklearn,mlflow]` and pytest. The library never starts a server itself.
Primary APIs: [MlflowClient](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html)
and [tracking server](https://mlflow.org/docs/latest/tracking/server/).
