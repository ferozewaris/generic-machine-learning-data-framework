# Model source trust and loading

T022 is in progress. The current `gmldf.model_lifecycle.trust.read_artifact`
primitive returns verified bytes. `local.read_bundle` decodes the bounded version-1
archive and verifies its internal evidence and external version/run identity. Native
compatibility checks and the public predictor are not implemented yet.

The caller explicitly configures `RunContext.trusted_artifact_roots`. An empty
list denies every model source. The output `artifact_root` grants no read trust.
The local reader additionally requires `local_model_bundle_load` in the context
capability allowlist. Source trust and SHA-256 integrity are separate checks.

The local POSIX profile resolves the source and approved roots, checks physical
containment below a root, then opens every directory and the file through pinned
descriptors with no-follow flags. A path or symlink changed during opening cannot
redirect a read outside that hierarchy. Only regular files are read, through a
nonblocking descriptor, with a bounded read and the current bundle-size ceiling.
Wrong checksums, policy denial, unsupported secure-opening modes and resource
limits fail visibly through safe errors. No network fetch or archive extraction
occurs.

Approved roots must be controlled by writers the caller trusts. Root approval
is an explicit policy choice, not independent producer authentication, a digital
signature, or permission to execute pickle. A checksum supplied by an untrusted
writer does not approve that writer. The completed loader will separately gate
executable formats before any native deserialization. Python documents why
[pickle requires trusted data](https://docs.python.org/3.11/library/pickle.html).

The loader threat model covers these boundaries and assets:

- Artifact references and filenames can be forged or swapped. Explicit source
  roots, descriptor traversal and immutable checksums protect source selection.
- Model bytes may expose learned state or training history. User-owned storage
  permissions remain important; errors omit bytes and internal exception text.
- Malformed archives and oversized inputs can exhaust resources. The reader accepts exactly four stored, unencrypted entries with bounded sizes
  and central directory; it never extracts files. Duplicate manifest keys, missing
  preprocessing metadata and inconsistent metrics/trial evidence reject before
  any model deserialization. Version 1 does not accept ZIP64 or archive comments.
- Executable serialization can run code with the caller's OS permissions.
  Source approval, format/dependency validation and a separate pickle capability
  will precede deserialization; checksum equality alone never enables execution.

No new dependencies, authentication endpoints, external services, retention
policy or remote deployment are introduced by this slice. Dependency audits and
other first-release checks remain in the existing release backlog.

```sh
.venv/bin/python -m pytest tests/unit/model_lifecycle/test_trust.py tests/contract/core/test_run_types.py -q
```
