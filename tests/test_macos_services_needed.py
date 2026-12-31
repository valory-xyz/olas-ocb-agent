"""Temporary: which tool needs which entry of MACH_SERVICES."""

import shlex
import sys

import pytest
from test_sandbox_rules import SEATBELT

from olas_ocb_agent import sandbox
from olas_ocb_agent.model import ScriptedModel
from olas_ocb_agent.runtime import build


@pytest.mark.skipif(not SEATBELT, reason="macOS only")
def test_report(tmp_path, monkeypatch):
    url, py = "https://pypi.org/simple/iniconfig/", shlex.quote(sys.executable)
    tools = {
        "curl": f"curl -fsS -o /dev/null {url}",
        "/usr/bin/curl": f"/usr/bin/curl -fsS -o /dev/null {url}",
        "git": "git ls-remote -q https://github.com/valory-xyz/olas-ocb-agent.git HEAD",
        "/usr/bin/git": "/usr/bin/git ls-remote -q https://github.com/valory-xyz/olas-ocb-agent.git HEAD",
        "git commit": "rm -rf r; git init -q r && git -C r -c user.email=a@b.c commit -q --allow-empty -m x",
        "whoami": "whoami && id -Gn && echo ~$(whoami)",
        "python": f"{py} -c \"import urllib.request as u; u.urlopen('{url}', timeout=20).read()\"",
        "home": f"env -u HOME {py} -c \"import os; assert os.path.expanduser('~') != '~'\"",
        "/usr/bin/python3": f"/usr/bin/python3 -c \"import urllib.request as u; u.urlopen('{url}', timeout=20).read()\"",
        "node": f"node -e \"fetch('{url}').then(r => process.exit(r.ok ? 0 : 1))\"",
        "uv": f"rm -rf t; uv pip install -q --no-cache --target t iniconfig -p {py}",
        "uv system certs": f"rm -rf t; UV_SYSTEM_CERTS=1 uv pip install -q --no-cache --target t iniconfig -p {py}",
        "uv native tls": f"rm -rf t; uv pip install --native-tls -q --no-cache --target t iniconfig -p {py}",
    }
    everything, out = sandbox.MACH_SERVICES, []
    variants = {"all": everything, "none": ()} | {f"no {s}": tuple(x for x in everything if x != s) for s in everything}
    for i, (name, services) in enumerate(variants.items()):
        monkeypatch.setattr(sandbox, "MACH_SERVICES", services or ("xyz.none",))
        (tmp_path / str(i)).mkdir()
        rt = build(tmp_path / str(i), model=ScriptedModel([]), sandbox="auto", sessions_dir=tmp_path / "s")
        for tool, cmd in tools.items():
            r = rt.shell.run(cmd, timeout=25)
            if r["returncode"] != 0 or name == "all":
                out.append(f"REPORT {name} | {tool} | {r['returncode']} | {r['output'].strip()[-160:]!r}")
        rt.close()
    pytest.fail("\n".join(out))
