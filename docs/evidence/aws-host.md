# User-managed AWS host evidence

Status: candidate/unverified. No AWS account/host has been accessed. Six recipe
contracts and six artifact-transfer contracts (including the actual S3 SDK request
shape) pass locally. Three real S3/host gates collect but have not run. T077 remains
incomplete; neither SDK mocks nor a local container is AWS-host evidence.

The caller supplies an existing compatible Python/container host, native AWS
workload identity, approved S3 input/output prefixes and a durable mounted output
directory. The library does not choose or create EC2/ECS/EKS/Batch/SageMaker
resources, register images, launch jobs or manage their lifecycle. Install the
built wheel with the compatible S3/pandas extras and sklearn for the training
example using the operator's existing procedure. Native Linux/container/package
compatibility must be recorded from that host.

Adapt examples/environments/aws/data.yaml and train.yaml to an approved existing
synthetic CSV, explicit region and fresh result keys. Connection credential_refs
are empty: the native SDK uses the host's workload identity. No access keys or
session tokens are embedded. The fixture requires int64 ID, float64 x and string
segment/label, with enough rows/classes for the declared stratified split.

`run_workflow(config_path, run_id=unique_id, output_dir=durable_mount)` uses the
normal public API and returns the normal RunResult. It neither selects another
engine nor discovers a distributed cluster. Metadata and native model bundles
persist beneath the supplied output directory. Source/output S3 capabilities are
still planned until their live gates pass.

## Explicit model-bundle copy

`publish_models(result, output_dir=..., prefix="s3://approved-bucket/models",
region=..., max_bytes=...)` is a separate explicit iterator. It validates the
artifact publication capability before opening a bundle, reads only approved
checksum-verified native model bytes below that run's local root, and yields a
receipt after each remote copy. Record each yielded receipt immediately so prior
commits remain visible if a later independent copy fails. No cross-output
transaction is implied.

The S3ArtifactPublisher profile is planned until real artifact-copy evidence
passes. It transfers opaque bytes with the native S3 driver's single create-only
PUT; it does not label binary data as CSV/Parquet, deserialize a model, register a
model or deploy an endpoint. Checksum/byte bounds are checked before the client
opens. A lost acknowledgement is unknown; acknowledged publication survives
cleanup failure. Existing keys cannot be replaced; retries remain disabled.
Only existing source model artifacts with UUID versions are exported by the
example. The library-wide local bundle read ceiling still applies when the caller
sets a lower publication limit; no lower peak-memory guarantee is claimed.

Remote copies preserve the bundle bytes/checksum and receive their own S3 commit
ID. Original local ArtifactRefs are not silently rewritten. Remote native loading
is not enabled by copying a bundle; any later download/loading needs its own
explicit trust/compatibility approval. This is artifact persistence, not serving.

## Real acceptance

First run the explicit opaque-copy provider gate against an approved existing S3
prefix with workload identity. Set GMLDF_TEST_S3_ARTIFACT_APPROVED=1,
GMLDF_TEST_S3_ARTIFACT_PREFIX and GMLDF_TEST_S3_REGION:

```sh
python -m pytest tests/integration/data_io/test_s3_artifacts.py -m integration -q
```

It copies synthetic bytes, reads back a pinned object and checks existing-key
protection. Only the exact generated key/version is cleaned up when known. An
unacknowledged upload without readable metadata can require operator inspection
of that unique key; no broad prefix cleanup is attempted.

The host gate requires these explicit settings in the actual existing AWS host:

- GMLDF_TEST_AWS_HOST_APPROVED=1, ..._HOST_ID and ..._EXPECTED_ROLE_PREFIX
- ..._DATA_CONFIG, ..._TRAIN_CONFIG, ..._OUTPUT_ROOT and ..._REGION
- ..._RESULT_PREFIX and ..._ARTIFACT_PREFIX (approved isolated S3 destinations)

```sh
python -m pytest tests/integration/execution/test_aws_host.py -m integration -q
```

The gate verifies an assumed/workload-role credential source and STS identity,
public data/training execution, persisted runtime identity/outputs, and the exact
SHA256 of exported native model bundles read back from S3. It records each copy
receipt in s3-artifacts.jsonl and role/operator-host evidence in host-evidence.json.
The operator host ID is provenance, not cryptographic machine attestation.
Complete live connector/artifact evidence before promoting planned capabilities;
this gate never overrides status. Actual result/model objects are retained for
operator review and exact cleanup. No infrastructure/job-management requests are
made; the only AWS APIs used by the gate are identity and scoped object operations.
