"""Private IPC entry point; accepts only library-created temporary job files."""

import os
import pickle
import sys
from pathlib import Path

from gmldf.core.secrets import public_error


def main():
    job, output = map(Path, sys.argv[1:])
    try:
        with job.open("rb") as stream:
            function, args, kwargs = pickle.load(stream)
        payload = ("succeeded", function(*args, **kwargs))
    except Exception as cause:
        payload = ("failed", public_error(cause))
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
