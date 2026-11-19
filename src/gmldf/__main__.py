"""Command-line entry point; commands expose only implemented behavior."""

import argparse
import json
import sys
from pathlib import Path

from gmldf.core.config import ConfigError, load_config, validate_config
from gmldf.core.secrets import public_error


def _run(args) -> int:
    from gmldf.core.secrets import public_error
    from gmldf.execution.context import process_cancellation
    from gmldf.execution.local import exit_code, run_local

    try:
        with process_cancellation() as cancelled:
            result = run_local(
                args.config,
                profile=args.profile,
                run_id=args.run_id,
                output_dir=args.output_dir,
                trusted_artifact_roots=args.trusted_artifact_root,
                allow_pickle=args.allow_pickle,
                entry_point="cli",
                cancelled=cancelled,
                event_recorder=lambda event: print(
                    event.model_dump_json(), file=sys.stderr, flush=True
                ),
            )
    except (Exception, KeyboardInterrupt) as cause:
        error = public_error(cause)
        print(json.dumps({"error": error.model_dump(mode="json")}), file=sys.stderr)
        return (
            2 if error.code in {"CONFIG_INVALID", "CAPABILITY_UNSUPPORTED", "POLICY_DENIED"} else 1
        )
    print(result.model_dump_json(indent=2))
    return exit_code(result)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(
            2,
            json.dumps(
                {"error": {"code": "CONFIG_INVALID", "reason": "invalid choice or arguments"}}
            )
            + "\n",
        )


def main(argv: list[str] | None = None) -> int:
    parser = _Parser(prog="gmldf")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate config offline; no provider access")
    validate.add_argument("--config", type=Path, required=True)
    validate.add_argument("--profile")
    validate.add_argument("--output", type=Path)
    run = commands.add_parser("run", help="execute a workflow in the current host")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--profile")
    run.add_argument("--run-id", required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument(
        "--trusted-artifact-root",
        type=Path,
        action="append",
        default=[],
        help="approve a local directory for model reads (repeatable)",
    )
    run.add_argument(
        "--allow-pickle",
        action="store_true",
        help="permit executable pickle loading from approved model roots",
    )
    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args)
    try:
        workflow = load_config(args.config)
        if args.profile is not None:
            config = workflow.model_dump(exclude_unset=True)
            config["execution"]["profile"] = args.profile
            workflow = validate_config(config)
    except ConfigError as exc:
        print(
            json.dumps(
                {"error": {"code": exc.code, "path": public_error(exc).path, "reason": exc.reason}}
            ),
            file=sys.stderr,
        )
        return 2
    report = {
        "valid": True,
        "scope": "configuration",
        "name": workflow.name,
        "kind": workflow.kind,
        "engine": workflow.engine,
        "profile": workflow.execution.profile,
        "capabilities_checked": False,
    }
    content = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(content)
        except OSError:
            print(
                json.dumps(
                    {"error": {"code": "OUTPUT_INCOMPLETE", "reason": "cannot_write_report"}}
                ),
                file=sys.stderr,
            )
            return 1
    print(content, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
