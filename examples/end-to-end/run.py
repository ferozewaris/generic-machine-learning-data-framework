"""Run synthetic data and train-to-inference recipes in a fresh workspace."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from gmldf import HostContext, run

EXAMPLES = Path(__file__).resolve().parents[1]
RECIPES = {
    "data": "data-only",
    "data-polars": "data-polars",
    "data-duckdb": "data-duckdb",
    "classification": "classification",
    "regression": "regression",
    "clustering": "clustering",
    "forecasting": "forecasting",
}


def execute(config, context):
    result = run(config, context=context)
    if result.status != "succeeded":
        raise RuntimeError(f"Workflow {context.run_id} failed; inspect {config.parent / 'runs'}")
    return result


def run_example(name, workspace):
    source = EXAMPLES / RECIPES[name]
    folder = workspace / name
    folder.mkdir()
    for filename in ("workflow.yaml", "inference.yaml", "input.csv", "features.csv"):
        path = source / filename
        if path.is_file():
            shutil.copy2(path, folder / filename)
    if name == "forecasting":
        subprocess.run(
            [
                sys.executable,
                str(source / "generate.py"),
                "--output-dir",
                str(folder / "generated"),
            ],
            check=True,
            timeout=30,
        )
    result = execute(
        folder / "workflow.yaml",
        HostContext(
            run_id="data" if name.startswith("data") else "train",
            output_dir=Path("runs"),
        ),
    )
    summary = {"status": result.status, "workspace": str(folder)}
    if result.training is None:
        return summary
    training = result.training
    inference = folder / "inference.yaml"
    config = yaml.safe_load(inference.read_text())
    config["model"]["uri"] = training.model.uri
    inference.write_text(yaml.safe_dump(config, sort_keys=False))
    execute(
        inference,
        HostContext(
            run_id="infer",
            output_dir=Path("runs"),
            trusted_artifact_roots=(folder / "runs/train",),
            allow_pickle=True,
        ),
    )
    summary.update(
        model=training.model.model_dump(mode="json"),
        assessment=training.assessment.model_dump(mode="json"),
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[*RECIPES, "all"], default="data")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    workspace = args.output_dir.absolute()
    try:
        workspace.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("output directory already exists; select a fresh workspace")
    names = RECIPES if args.scenario == "all" else [args.scenario]
    summaries = {name: run_example(name, workspace) for name in names}
    document = json.dumps(summaries, indent=2, allow_nan=False)
    (workspace / "summary.json").write_text(document + "\n")
    print(document)


if __name__ == "__main__":
    main()
