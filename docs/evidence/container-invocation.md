# Local Docker invocation evidence

Executed 2026-12-01 with Docker Desktop engine29.9.2 on the local macOS host.
Docker Desktop was installed but stopped; starting it made the daemon available.
The existing acceptance test built the unchanged example image from its allowlisted
context and invoked the installed package with synthetic data.

```sh
.venv/bin/python -m pytest tests/integration/execution/test_container.py -m integration -q
```

Result: **1 passed in261.82s**. The image uses UID/GID10001, a read-only root
filesystem, read-only config/input mount, writable dedicated host-output mount,
network disabled and an ephemeral `/tmp`. Exact three-row CSV output and the
persisted RunResult matched the returned result. No external service was contacted
at runtime. Image build downloaded public base/dependency artifacts.

Recorded image and actual workflow identity:

```json
{
  "image_id": "sha256:56d47f770804cd81918f0b05d74a1b6185aa062699674275046138a68e2011be",
  "architecture": "arm64",
  "os": "linux",
  "runtime": {
    "run_id": "container",
    "attempt_id": "attempt_9f38306b0909435aac8f0c0f9de3e21c",
    "config_digest": "sha256:c7b6477f2eedef4aed89a9d6e80f66a28796e8d81ece3f6dbfe21e785e6de276",
    "code_version": "0.1.0a1",
    "environment": {
      "python": "3.11.18",
      "platform": "Linux-7.0.14-linuxkit-aarch64-with-glibc2.41",
      "pydantic": "2.14.3",
      "PyYAML": "6.0.3",
      "pandas": "3.1.1",
      "numpy": "2.4.6",
      "python-dateutil": "2.9.0.post0",
      "six": "1.17.0",
      "tzdata": "2026.6"
    }
  }
}
```

The base image resolved to
`python:3.11.18-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34`.
The image includes the pinned pandas/Parquet/ARIMA installation; this gate proves
the CSV/data invocation only, not Linux model fits or every optional backend.
The test removed its uniquely tagged test image afterward. Existing user images,
containers, volumes and settings were preserved; Docker Desktop remains running.

Kubernetes, managed platform hosts, cloud identities and enterprise databases
require their own native evidence. Docker availability does not establish those
capabilities. Nothing was published or deployed remotely.
