"""What the agent's commands can and can't reach. Each refusal has a control: the same thing, outside the sandbox, works."""

import contextlib
import json
import os
import platform
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from in_sandbox import any_linux, linux, macos, sandboxed

from olas_ocb_agent import sandbox
from olas_ocb_agent.connect_client import url_port
from olas_ocb_agent.model import ScriptedModel
from olas_ocb_agent.runtime import build
from olas_ocb_agent.shell import PersistentShell

REFUSE = 0x00050001
ALLOW = 0x7FFF0000
X86, ARM, I386, ARM32 = 0xC000003E, 0xC00000B7, 0x40000003, 0x40000028


# ---- the Linux filter ------------------------------------------------------------------------------------------


def verdict(program: bytes, arch: int, nr: int, *args: int) -> int:
    """What the kernel would answer: the filter run over one system call."""
    data = struct.pack("<IIQ6Q", nr, arch, 0, *args, *[0] * (6 - len(args)))
    steps, at, acc = list(struct.iter_unpack("<HBBI", program)), 0, 0
    while True:
        op, yes, no, k = steps[at]
        at += 1
        if op == 0x20:
            acc = struct.unpack_from("<I", data, k)[0]
        elif op == 0x54:
            acc &= k
        elif op == 0x15:
            at += yes if acc == k else no
        elif op == 0x35:
            at += yes if acc >= k else no
        else:
            assert op == 0x06
            return k


@pytest.mark.parametrize(
    ("machine", "arch", "socket_call", "pair_call", "other_arch"),
    [
        ("x86_64", X86, 41, 53, I386),
        ("AMD64", X86, 41, 53, ARM),
        ("aarch64", ARM, 198, 199, ARM32),
        ("arm64", ARM, 198, 199, X86),
    ],
)
def test_the_filter_for_each_processor_type(machine, arch, socket_call, pair_call, other_arch):
    f = sandbox.local_socket_filter(machine)
    assert verdict(f, arch, socket_call, socket.AF_INET, 1) == ALLOW
    assert verdict(f, arch, socket_call, 10, 2) == ALLOW  # AF_INET6
    assert verdict(f, arch, socket_call, 1, 1) == REFUSE
    assert verdict(f, arch, socket_call, 1 | 7 << 32, 1) == REFUSE  # the kernel reads the low half
    for kind, answer in ((1, ALLOW), (5, ALLOW), (2, REFUSE), (3, REFUSE)):  # stream, seqpacket; datagram, raw
        assert verdict(f, arch, pair_call, 1, kind) == answer
        assert verdict(f, arch, pair_call, 1, kind | 0o2004000) == answer  # with SOCK_CLOEXEC and SOCK_NONBLOCK
    assert verdict(f, arch, 425, 8) == REFUSE  # io_uring_setup
    assert verdict(f, arch, 0) == verdict(f, arch, 59) == verdict(f, arch, 221) == ALLOW  # read; execve on each
    assert verdict(f, other_arch, 0) == REFUSE
    assert verdict(f, X86, 0x40000000 | 41, 2, 1) == REFUSE  # x32


def test_an_unknown_processor_type_stops_the_start(tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox.platform, "system", lambda: "Linux")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(sandbox.platform, "machine", lambda: "riscv64")
    for start in (sandbox.resolve, lambda: sandbox.wrapper_for(tmp_path)):
        with pytest.raises(sandbox.SandboxUnavailable, match="processor type \\(riscv64\\)") as e:
            start()
        assert "\n" not in str(e.value) and "--sandbox none" in str(e.value)


@any_linux
def test_every_start_gets_a_filter_of_its_own():
    wrapper = sandbox.bwrap_args(Path("/x"), [], [])
    want = sandbox.local_socket_filter(platform.machine())
    for _ in range(2):
        with sandbox.launch(wrapper) as (argv, (fd,)):
            assert argv[argv.index("--seccomp") + 1] == str(fd) and sandbox.FILTER_FD not in argv
            assert os.read(fd, 4096) == want
    with sandbox.launch(["env"]) as started:
        assert started == (["env"], ())


# Loads the filter given on argv into this process, then runs the rest of the script under it.
UNDER_FILTER = """
import ctypes, sys
f = bytes.fromhex(sys.argv[1])
class Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_char_p)]
libc = ctypes.CDLL(None, use_errno=True)
assert libc.prctl(38, 1, 0, 0, 0) == 0
assert libc.prctl(22, 2, ctypes.byref(Prog(len(f) // 8, f)), 0, 0) == 0, ctypes.get_errno()
"""

SOCKETS = """
import asyncio, socket, subprocess, sys
def tried(what, f):
    try:
        f()
        print(what, "ok")
    except OSError as e:
        print(what, type(e).__name__)
def to(address, kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_UNIX, kind) as s:
        s.connect(address)
def pair(kind):
    for s in socket.socketpair(socket.AF_UNIX, kind):
        s.close()
for name in sys.argv[2:]:
    tried("local", lambda: to(name.replace("@", "\\0")))
tried("datagram-pair", lambda: pair(socket.SOCK_DGRAM))
tried("stream-pair", lambda: pair(socket.SOCK_STREAM))
tried("tcp", lambda: socket.create_server(("127.0.0.1", 0)).close())
tried("lookup", lambda: socket.getaddrinfo("localhost", 80))
tried("asyncio", lambda: asyncio.run(asyncio.sleep(0)))
tried("program", lambda: subprocess.run(["true"], check=True))
"""


@contextlib.contextmanager
def local_server(address: str):
    with socket.socket(socket.AF_UNIX) as s:
        s.bind(address)
        s.listen(8)
        yield address


@pytest.fixture
def short_tmp():
    """A temp dir with a name short enough for a socket file."""
    d = tempfile.mkdtemp(dir="/tmp")
    yield Path(d)
    shutil.rmtree(d)


@pytest.fixture
def local_addresses(short_tmp):
    """Local sockets that something listens on: in /tmp, one without a file, and one in /run where there is one."""
    named = f"@ocb-test-{os.getpid()}"
    with local_server(f"{short_tmp}/s"), local_server(named.replace("@", "\0")):
        bus = Path("/run/dbus/system_bus_socket")
        yield [f"{short_tmp}/s", named, *([str(bus)] if bus.exists() else [])]


def _checked(output: str, addresses: list[str]) -> None:
    lines = output.strip().split("\n")
    assert lines[: len(addresses)] == ["local PermissionError"] * len(addresses), output
    rest = ["datagram-pair PermissionError", "stream-pair ok", "tcp ok", "lookup ok", "asyncio ok", "program ok"]
    assert lines[len(addresses) :] == rest, output


@any_linux
def test_the_kernel_applies_the_filter(local_addresses):
    f = sandbox.local_socket_filter(platform.machine()).hex()

    def run(script):
        argv = [sys.executable, "-c", script, f, *local_addresses]
        r = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=60)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()

    assert "Error" not in run(SOCKETS)  # the control
    _checked(run(UNDER_FILTER + SOCKETS), local_addresses)


# ---- the shell, in the sandbox of this system ----------------------------------------------------------------------


@pytest.fixture
def session(tmp_path):
    """A session in a plain folder: no Connect."""
    ws = tmp_path / "ws"
    ws.mkdir()
    rt = build(ws, model=ScriptedModel([]), sandbox="auto", sessions_dir=tmp_path / "sessions")
    yield rt.shell
    rt.close()


def script(path: Path, text: str) -> str:
    path.write_text(text)
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(path))}"


def outside(cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=False, timeout=60)


def failure(session, cmd: str, control_dir: str = ".") -> tuple[str, bool]:
    """Why `cmd` fails, and whether the last try failed outside the sandbox (the control); tried twice, as a connection may drop."""
    errors, control_failed = [], False
    for _ in range(2):
        try:
            o = outside(f"cd {control_dir} && {cmd}")
            control_failed, why = o.returncode != 0, o.stderr
        except subprocess.TimeoutExpired as e:
            control_failed, why = True, str(e)
        if control_failed:
            errors.append(f"outside: {cmd}: {why}")
        elif (r := session.run(cmd))["returncode"] != 0:
            errors.append(f"{cmd}: {r}")
        else:
            return "", False
    return "\n".join(errors), control_failed


@linux
def test_linux_commands_have_no_local_sockets(session, local_addresses):
    cmd = f"{script(Path(session.cwd) / 'sockets.py', SOCKETS)} - {shlex.join(local_addresses)}"
    _checked(session.run(cmd)["output"], local_addresses)
    assert session.run("sleep 30", timeout=1)["timed_out"]  # killed, and a new shell started
    _checked(session.run(cmd)["output"], local_addresses)


@sandboxed
def test_the_web_stays_open(session):
    cmd = f"{shlex.quote(sys.executable)} -c \"import socket; socket.create_connection(('github.com', 443), 10)\""
    error, control_failed = failure(session, cmd)
    if control_failed:
        pytest.skip(f"offline: {error}")
    assert not error, error


@sandboxed
def test_signals_stay_in_the_sandbox(session):
    os.kill(os.getpid(), 0)  # the control
    assert session.run(f"kill -0 {os.getpid()}")["returncode"] != 0
    assert session.run("sleep 30 & kill $! && ! wait $!")["returncode"] == 0


# ---- macOS -------------------------------------------------------------------------------------------------------


def appears(path: Path, within: float) -> bool:
    end = time.monotonic() + within
    while not path.exists() and time.monotonic() < end:
        time.sleep(0.1)
    return path.exists()


@macos
def test_macos_commands_have_no_local_sockets(session, short_tmp):
    probe = script(
        Path(session.cwd) / "s.py", "import socket, sys\nsocket.socket(socket.AF_UNIX).connect(sys.argv[1])\n"
    )
    with local_server(f"{short_tmp}/s"):
        cmd = f"{probe} {short_tmp}/s"
        assert outside(cmd).returncode == 0
        assert session.run(cmd)["returncode"] != 0
        assert session.run("sleep 30", timeout=1)["timed_out"]  # killed, and a new shell started
        assert session.run(cmd)["returncode"] != 0


@macos
def test_macos_commands_start_no_launchd_job(session, short_tmp):
    def submit(label, marker):
        return f"launchctl submit -l {label} -- /usr/bin/touch {marker}"

    label = f"xyz.valory.ocb-test-{os.getpid()}"
    try:
        assert outside(submit(f"{label}-a", short_tmp / "a")).returncode == 0
        assert appears(short_tmp / "a", 20)
        session.run(submit(f"{label}-b", short_tmp / "b"))
        assert not appears(short_tmp / "b", 5)
    finally:
        outside(f"launchctl remove {label}-a; launchctl remove {label}-b")


@macos
def test_macos_commands_open_no_app(session, short_tmp):
    for name in ("a", "b"):
        macos_dir = short_tmp / f"{name}.app" / "Contents" / "MacOS"
        macos_dir.mkdir(parents=True)
        (macos_dir / name).write_text(f"#!/bin/sh\ntouch {short_tmp / name}\n")
        (macos_dir / name).chmod(0o755)
        (macos_dir.parent / "Info.plist").write_text(
            '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleExecutable</key>'
            f"<string>{name}</string><key>CFBundleIdentifier</key><string>xyz.valory.ocb-test.{name}</string>"
            "<key>CFBundlePackageType</key><string>APPL</string></dict></plist>"
        )
    r = outside(f"open -g {short_tmp}/a.app")
    assert appears(short_tmp / "a", 20), r.stderr
    assert session.run(f"open -g {short_tmp}/b.app")["returncode"] != 0
    assert not appears(short_tmp / "b", 5)


@macos
def test_macos_commands_script_no_app(session):
    cmd = "osascript -e 'tell application \"Finder\" to get name of startup disk'"  # only Finder can answer this
    r = outside(cmd)
    assert r.returncode == 0 and r.stdout.strip(), r.stderr
    assert session.run(cmd)["returncode"] != 0


TERMINAL = """
import fcntl, os, sys, termios
def tried(what, f):
    try:
        f()
        print(what, "ok")
    except OSError as e:
        print(what, type(e).__name__)
name = sys.argv[1]
tried("write", lambda: os.write(os.open(name, os.O_WRONLY | os.O_NOCTTY), b"x"))
tried("read", lambda: os.open(name, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK))
def type_into_it():
    fd = os.open(name, os.O_RDWR)
    fcntl.ioctl(fd, termios.TIOCSCTTY, 0)  # typing needs it to be this session's own terminal
    fcntl.ioctl(fd, termios.TIOCSTI, b"y")
    termios.tcflush(fd, termios.TCOFLUSH)  # or macOS waits at exit for someone to read the output
os.setsid()
tried("type", type_into_it)
"""


@macos
def test_macos_commands_use_no_other_terminal(session):
    cmd = script(Path(session.cwd) / "t.py", TERMINAL)

    def on_a_terminal(run) -> str:  # one each: the control's is closed to others once its session ends
        main, sub = os.openpty()
        try:
            return run(f"{cmd} {os.ttyname(sub)}").strip()
        finally:
            os.close(main)
            os.close(sub)

    assert on_a_terminal(lambda c: outside(c).stdout) == "write ok\nread ok\ntype ok"
    refused = "write PermissionError\nread PermissionError\ntype PermissionError"
    assert on_a_terminal(lambda c: session.run(c)["output"]) == refused


@macos
def test_macos_commands_look_up_no_other_service(session):
    cmd = "command -v scutil && echo list | scutil"  # the keys of the system configuration service, which only that service can list
    assert "subKey" in outside(cmd).stdout
    r = session.run(cmd)
    assert "/scutil" in r["output"] and 0 <= r["returncode"] < 126, r  # 126 and 127: the shell couldn't start it
    assert "subKey" not in r["output"]


@macos
def test_macos_tools_work(session):
    """git, curl, python, node and uv, over HTTPS."""
    url = "https://pypi.org/simple/iniconfig/"
    commands = [
        f"curl -fsS -o /dev/null {url}",
        "git ls-remote -q https://github.com/valory-xyz/olas-ocb-agent.git HEAD",
        "git init -q r && git -C r -c user.name=a -c user.email=a@b.c commit -q --allow-empty -m x && whoami",
        f"{shlex.quote(sys.executable)} -c \"import urllib.request as u; u.urlopen('{url}', timeout=20).read()\"",
        f"node -e \"fetch('{url}').then(r => process.exit(r.ok ? 0 : 1))\"",
        f"rm -rf v && uv venv -q -p {shlex.quote(sys.executable)} v && VIRTUAL_ENV=v uv pip install -q iniconfig",
        f"UV_SYSTEM_CERTS=1 uv pip install -q --target t iniconfig -p {shlex.quote(sys.executable)}",
    ]
    failed, left_out = [], []
    with tempfile.TemporaryDirectory() as d:
        for cmd in commands:
            host = next((h for h in ("pypi.org", "github.com") if h in cmd or "uv pip" in cmd), None)
            error, control_failed = failure(session, cmd, d)
            if control_failed and host and outside(f"curl -fsS -m 20 -o /dev/null https://{host}").returncode != 0:
                left_out.append(error)  # the host is down, not the tool
            elif error:
                failed.append(error)
    assert not failed, "\n".join(failed)
    if left_out:
        pytest.skip("host down, not checked: " + "; ".join(left_out))


class _Answers(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.seen.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_PATCH = do_POST

    def log_message(self, *a):
        pass


class _V6(HTTPServer):
    address_family = socket.AF_INET6


@macos
def test_macos_commands_reach_connect_through_the_broker(connect_ws, mock):
    port = urlsplit(mock.url).port
    v6 = _V6(("::1", port), _Answers)
    v6.seen = []
    threading.Thread(target=v6.serve_forever, daemon=True).start()
    rt = build(connect_ws, model=ScriptedModel([]), approval="auto", sandbox="auto")
    try:
        r = rt.shell.run("pearl wallet_info")
        assert r["returncode"] == 0 and json.loads(r["output"])["chains"], r["output"]
        hosts = ("127.0.0.1", "localhost", "0.0.0.0", "[::1]", "[::ffff:127.0.0.1]")
        for host in hosts:
            for method, path in (("POST", "chat"), ("PATCH", "settings"), ("POST", "session")):
                cmd = f"curl -s -m 5 -o /dev/null -X {method} http://{host}:{port}/{path}"
                assert rt.shell.run(cmd)["returncode"] == 7, cmd  # couldn't connect
        assert v6.seen == []
        for host in hosts:  # the control
            assert outside(f"curl -s -m 5 -o /dev/null http://{host}:{port}/settings").returncode == 0, host
        assert v6.seen
    finally:
        rt.close()
        v6.shutdown()
        v6.server_close()


def test_the_profile_takes_the_port_of_the_workspace(connect_ws, mock, tmp_path, monkeypatch):
    from olas_ocb_agent import runtime

    seen, real = [], runtime.wrapper_for
    monkeypatch.setattr(runtime, "wrapper_for", lambda *a, **k: (seen.append(k["connect_port"]), real(*a, **k))[1])
    build(connect_ws, model=ScriptedModel([]), sandbox="none").close()
    (tmp_path / "plain").mkdir()
    build(tmp_path / "plain", model=ScriptedModel([]), sandbox="none").close()
    assert seen == [urlsplit(mock.url).port, None]
    assert (url_port("http://localhost/mcp/"), url_port("https://localhost/mcp/")) == (80, 443)
    rule = '(deny network-outbound (remote ip "*:8716"))'
    assert rule in sandbox.seatbelt_profile(tmp_path, [], [], connect_port=8716)
    assert "remote ip" not in sandbox.seatbelt_profile(tmp_path, [], [])
    assert 'file-ioctl (regex #"^/dev/ttys[0-9]+$")' in sandbox.seatbelt_profile(tmp_path, [], [])


def test_the_profile_refuses_system_services_but_two(tmp_path):
    profile = sandbox.seatbelt_profile(tmp_path, [], [])
    names = ("com.apple.system.opendirectoryd.libinfo", "com.apple.trustd.agent")
    allowed = " ".join(f'(global-name "{n}")' for n in names)
    assert f"(deny mach-lookup job-creation lsopen appleevent-send)(allow mach-lookup {allowed})" in profile
    assert profile.count("mach-lookup") == 2  # and no later rule changes it


@any_linux
def test_no_command_runs_when_the_filter_cant_be_set_up(tmp_path, monkeypatch):
    def refuse(name):
        raise OSError("no descriptor left")

    monkeypatch.setattr(sandbox.os, "memfd_create", refuse)
    started = tmp_path / "started"
    sh = PersistentShell(str(tmp_path), wrapper=["touch", str(started), sandbox.FILTER_FD], timeout=5)
    r = sh.run("echo hi")
    assert r["returncode"] == -1 and "no descriptor left" in r["output"]
    assert not started.exists()
