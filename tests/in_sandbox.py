"""Run one command through a sandbox wrapper, as the agent's shell is started."""

import subprocess

from olas_ocb_agent.sandbox import launch


def in_sandbox(wrap: list[str], *argv: str, **kwargs) -> subprocess.CompletedProcess:
    with launch(wrap) as (wrapper, fds):
        return subprocess.run(
            [*wrapper, *argv], pass_fds=fds, capture_output=True, text=True, check=False, timeout=60, **kwargs
        )
