"""Normal public API invocation inside an existing caller-owned Databricks runtime."""

from gmldf import HostContext, run


def run_workflow(config, *, session, run_id, output_dir, credential_resolver=None):
    return run(
        config,
        context=HostContext(
            run_id=run_id,
            output_dir=output_dir,
            engine_session=session,
            session_engine="spark",
            credential_resolver=credential_resolver,
        ),
    )
