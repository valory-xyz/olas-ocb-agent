"""Which tests need which sandbox, and one command run through its wrapper, as the agent's shell is started."""

import platform
import shutil
import subprocess

import pytest

from olas_ocb_agent.sandbox import launch

_SEATBELT = platform.system() == "Darwin" and shutil.which("sandbox-exec")
_BWRAP = platform.system() == "Linux" and shutil.which("bwrap")
macos = pytest.mark.skipif(not _SEATBELT, reason="needs Seatbelt (macOS)")
linux = pytest.mark.skipif(not _BWRAP, reason="needs bubblewrap (Linux)")
sandboxed = pytest.mark.skipif(not (_SEATBELT or _BWRAP), reason="needs Seatbelt (macOS) or bubblewrap (Linux)")
any_linux = pytest.mark.skipif(platform.system() != "Linux", reason="Linux only")  # with or without bubblewrap


def in_sandbox(wrap: list[str], *argv: str, **kwargs) -> subprocess.CompletedProcess:
    with launch(wrap) as (wrapper, fds):
        return subprocess.run(
            [*wrapper, *argv], pass_fds=fds, capture_output=True, text=True, check=False, timeout=60, **kwargs
        )
