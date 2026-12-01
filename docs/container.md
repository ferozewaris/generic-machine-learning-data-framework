# User-owned container invocation

The example image installs the same package with pinned local CSV/Parquet and
naive/ARIMA dependencies. It has no job controller or infrastructure SDK.
From the repository root, with an existing local Docker daemon:

```sh
docker build -f examples/environments/container/Dockerfile -t gmldf-local .
mkdir -p examples/data-only/runs
# Grant the container's UID 10001 write access to this dedicated output directory.
docker run --rm --read-only --network none --tmpfs /tmp \
  --mount "type=bind,source=$PWD/examples/data-only,target=/work,readonly" \
  --mount "type=bind,source=$PWD/examples/data-only/runs,target=/work/runs" \
  gmldf-local run --config /work/workflow.yaml --run-id container_demo --output-dir runs
docker image inspect gmldf-local
```

Config/input mounts are read-only and outputs remain on the host. Set output
ownership/ACLs for UID10001 before invoking; do not make customer directories
world-writable. Existing business destinations and run IDs retain protection.
For forecasting, mount its recipe the same way and generate synthetic inputs
before invocation. The image build context uses an allowlist excluding credentials,
customer inputs, tests, build caches and Git metadata. Runtime user10001 is nonroot.
No credentials are baked in; configured external I/O requires explicitly supplied
host identity/secret mounts and appropriate network access instead of `--network none`.

The base tag and dependency constraints identify build inputs, not an immutable
published image. Record the actual image ID, architecture, OS and resulting run
identity from each tested build. Pin that tested digest in user-managed production
launch configuration. Nothing in the library builds, publishes, launches or
controls a container. The integration smoke test owns its unique local image and
removes only that image after execution.

Acceptance command (requires an existing authorized local Docker daemon):

```sh
.venv/bin/python -m pytest tests/integration/execution/test_container.py -m integration -q
```

Current checkpoint (2026-12-01): the real Docker Desktop Linux ARM64 acceptance
test passes, including installed-package invocation, nonroot/read-only runtime,
network-disabled execution and exact durable output/result checks. See the
[recorded image/runtime evidence](evidence/container-invocation.md). This verifies
the synthetic CSV/data path; Linux model fits, other architectures, Kubernetes and
external services retain separate gates.
