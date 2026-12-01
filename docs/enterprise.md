# Host-owned enterprise policy example

`examples/enterprise/policy.yaml` restricts connectors, operations, runtime profile
and output ids. `workflow.yaml` reuses the synthetic data-only recipe and its input;
no customer code or mandatory data layer convention is copied. Install
`gmldf[pandas]` to run the local demonstration from a trusted checkout:

```python
from pathlib import Path
import json
import yaml
from gmldf import HostContext, run
from gmldf.core.errors import FrameworkError
from gmldf.core.policy import Policy
from gmldf.core.secrets import public_error

root = Path("examples/enterprise").resolve()
# This policy file is trusted and owned by the host, not the workflow author.
policy = Policy.model_validate(yaml.safe_load((root / "policy.yaml").read_text()))
try:
    result = run(root / "workflow.yaml", context=HostContext(
        output_dir=root / "runs", policy=policy,
    ))
except FrameworkError as error:
    print(json.dumps({"event": "preflight_denied", "error": public_error(error).model_dump()}))
    raise SystemExit(2)
print(result.model_dump_json())
```

The first run writes `runs/result.csv` under the template directory. Default
publication preserves it; use a new explicit output path for a subsequent run.
Policy denial happens before business data access, credential resolution or run
metadata reservation. Therefore the host records a denial audit using
`public_error`; there is no invented successful run or persisted run event for
that rejected invocation. Persist that safe error in the host's approved audit
sink. Do not serialize an external exception, its cause, config, credentials or
raw data. Accepted runs retain the normal correlated library events/metadata.

A host may further restrict `allowed_capabilities` in `HostContext`. The policy's
`artifact_roots` matches exact artifact-root URIs, not recursive path prefixes;
choose a known `run_id` if authorizing a specific generated run root. Output
connector/id restrictions do not implement filesystem path confinement or database
row permissions. Platform permissions remain authoritative.

To reuse the workflow in another environment, bind its source/output locations and
named `connections` in a configuration mapping before calling `run`. For example,
a selected S3 source uses `connector: s3`, `format: csv`, `connection: environment`,
a credential-free object URI and bounded object options. Bind `connections.environment`
to that environment's region and secret *references*, and pass only a resolver
callback from the host. No secret values belong in YAML or copied Python modules.
A host-owned policy must explicitly allow that connector and the exact verified
capabilities. S3/ADLS/GCS currently remain planned pending live evidence; merely
changing the template cannot bypass that compatibility gate. The example tests
validate alternate connection bindings offline and prove that the local-only
policy rejects them before any resolver callback runs.

This is an in-process policy hook, not an IAM boundary, tenant isolation, SSO,
secret manager, identity broker or hosted governance service. Workflow authors
cannot select the trusted host policy. Use separate identities/roles, network and
storage permissions, and host controls for those platform responsibilities. The
library does not provision or alter them.

Verification: `tests/e2e/test_enterprise_policy.py` executes the allowed template,
proves denied operation/source/output/profile/output-id cases cannot perform
business I/O, and checks safe denial evidence/environment binding.
