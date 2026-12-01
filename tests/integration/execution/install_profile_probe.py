"""Isolated child-process probe; imports packages without creating service clients."""

import importlib
import importlib.metadata
import json
import platform
import re
import sys


def main():
    profile = json.loads(sys.argv[1])
    before = {name.split(".")[0] for name in sys.modules}
    import gmldf
    from gmldf import HostContext, run

    assert HostContext and callable(run)
    new_roots = {name.split(".")[0] for name in sys.modules} - before
    assert not new_roots & {
        "pandas",
        "numpy",
        "polars",
        "duckdb",
        "pyspark",
        "sklearn",
        "xgboost",
        "mlflow",
        "boto3",
        "azure",
        "google",
        "oracledb",
        "pyodbc",
        "databricks",
        "snowflake",
        "prophet",
        "statsmodels",
        "pyarrow",
    }
    imports = {}
    for module in profile["imports"]:
        try:
            importlib.import_module(module)
            imports[module] = "imported"
        except ImportError as cause:
            blocker = profile.get("allowed_import_blocker", {})
            assert (
                blocker.get("module") == module
                and type(cause).__name__ == blocker.get("type")
                and blocker.get("contains", "") in str(cause)
            )
            imports[module] = "blocked_external_runtime"
    versions, requirements = {}, {}
    for distribution in importlib.metadata.distributions():
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower()
        versions[name] = distribution.version
        requirements[name] = distribution.requires or []
    print(
        json.dumps(
            {
                "gmldf_path": gmldf.__file__,
                "environment": {
                    "python": platform.python_version(),
                    "sys_platform": sys.platform,
                    "machine": platform.machine(),
                    "platform": platform.platform(),
                },
                "versions": versions,
                "requirements": requirements,
                "imports": imports,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
