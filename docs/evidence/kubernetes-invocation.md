# Kubernetes invocation evidence

Status: manifest and artifact-comparison check implemented; live acceptance pending.
No existing authorized cluster/image/output artifacts are attached to this session.
No workload has been submitted and no Kubernetes context has been changed.

Use the container example to build and test an image, then replace the manifest's
example image tag with that immutable tested digest. The caller supplies existing
`gmldf-inputs` and `gmldf-outputs` PVCs. Inputs contain the same data-only recipe
(`workflow.yaml`, `input.csv`) used locally. It writes to `runs/result.csv`, with
`--run-id portable --output-dir runs`. The writable PVC is mounted at `/work/runs`
and must grant UID/GID10001 access. The image root and input mount are read-only;
a bounded ephemeral `/tmp` supports private worker IPC for compatible ML examples.
The Job has no retries. The library does not create PVCs, a Job, a cluster, an image
repository, or a service account. Users/platforms choose and launch this manifest.

Launch the same digest locally with identical `/work` paths, data/config/seed and
resource constraints. Retain each host's result JSON, CSV output, image ID and
runtime/architecture evidence. Record this JSON separately:

```json
{"local_image_id":"sha256:<actual-image-id>","kubernetes_image_id":"sha256:<same-image-id>","cluster_context":"<context>","namespace":"<namespace>","pod_uid":"<uid>","architecture":"<actual-arch>","captured_at":"<UTC time>"}
```

Set `GMLDF_LOCAL_RESULT`, `GMLDF_K8S_RESULT`, `GMLDF_LOCAL_OUTPUT`,
`GMLDF_K8S_OUTPUT`, and `GMLDF_HOST_EVIDENCE` to those actual local artifact paths.
Run `pytest tests/e2e/test_portability.py -m integration -q`. The test compares real
persisted outputs and refuses missing evidence; it neither launches nor manages
workloads. Its initial comparison covers the data-only example only. Training
parity and container/platform signal-stop behavior still require real evidence
with a supported explicitly configured model/seed/budget. Native CLI cancellation
evidence is recorded separately under T031 and does not verify cluster behavior.
