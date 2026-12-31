"""OS sandbox for the agent's shell.

macOS: Seatbelt (sandbox-exec), the same mechanism Claude Code uses there.
  - reads are denied for key material, all of ~/.operate but the Connect workspace, and the real connect token files;
  - writes are allowed only in the working directory and temp dirs, and denied for a few paths
    under them that the harness reads as instructions (deny_write);
  - signals stay inside the sandbox; other terminals, local (Unix) sockets and system services are refused, but for
    name lookup and MACH_SERVICES;
  - the web stays open (the agent needs it, and the broker).
Linux (and Windows through WSL2): bubblewrap (`bwrap`), the mechanism Claude Code uses there.
  - the filesystem is mounted read-only, with the workspace and temp dirs writable;
  - denied files are covered by /dev/null (reading them fails) and denied directories by an empty read-only tmpfs;
    a covered path is a mount point, so it can't be renamed or replaced either;
  - a system-call filter refuses local (Unix) sockets, io_uring and 32-bit calls (local_socket_filter);
  - the network stays shared; the shell gets its own PID namespace and session and dies with olas-ocb-agent.
Elsewhere (native Windows), or with the tool missing: --sandbox auto refuses to start, with a one-line message
saying what to install. Only an explicit --sandbox none runs without a sandbox; the broker's policy still applies.

The sandbox is what turns "never read .mcp.json" from an instruction into a fact.
"""

from __future__ import annotations

import contextlib
import os
import platform
import shutil
import struct
import tempfile
from collections.abc import Iterator
from pathlib import Path

HOME = Path.home()
SEATBELT, BWRAP = "macOS Seatbelt", "Linux bubblewrap"
ACTIVE = (SEATBELT, BWRAP)  # wrapper_for's descriptions when a sandbox runs; any other means none does

DEFAULT_DENY_READ = [
    # Pearl's home as a whole: keys, wallets, and every service's config.json and keys.json. The Connect workspace
    # inside it is read again (allow_read): naming the secrets one by one always missed some.
    HOME / ".operate",
    HOME / ".ssh",
    HOME / ".aws",
    HOME / ".gnupg",
    HOME / ".config" / "gh",
    HOME / ".netrc",
    HOME / "Library" / "Keychains",
]

DEFAULT_EXTRA_WRITE = [
    Path("/private/tmp"),  # macOS
    Path("/private/var/folders"),  # macOS
    Path("/tmp"),  # Linux (on macOS a link to /private/tmp)
    Path("/var/tmp"),
]
# Not the user's caches (~/.cache, ~/Library/Caches): code outside the sandbox runs from them later (uv hard-links
# installed packages from its cache, pip installs cached wheels, pre-commit runs its hook envs, Homebrew pours
# downloaded bottles), and a list of the dangerous ones always missed some. The agent's tools get caches of their own
# in its directory (the workspace's install_bin sets XDG_CACHE_HOME, UV_CACHE_DIR, PIP_CACHE_DIR, ...).

# The macOS system services a command may look up: each is here for the named tools that need it.
MACH_SERVICES = (
    "com.apple.SystemConfiguration.DNSConfiguration",  # curl, git, node, python: the resolvers for name lookup
    "com.apple.SystemConfiguration.configd",  # uv, python (urllib): the system's proxy settings
    "com.apple.system.opendirectoryd.libinfo",  # git, python: the user's name and home directory
    "com.apple.trustd.agent",  # curl, git, uv: HTTPS certificates
)
NAME_LOOKUP_SOCKET = "/private/var/run/mDNSResponder"

DEFAULT_DENY_WRITE: list[Path] = []  # paths under the writable ones that stay read-only for every session


def _sb_str(p: Path | str) -> str:
    return '"' + str(p).replace("\\", "\\\\").replace('"', '\\"') + '"'


def seatbelt_profile(
    workspace: Path,
    deny_read: list[Path],
    extra_write: list[Path],
    deny_write: list[Path] | None = None,
    protect: list[Path] | None = None,
    allow_read: list[Path] | None = None,
    connect_port: int | None = None,
) -> str:
    # A rule names a path and mounts nothing, so one the shell can't reach costs nothing and is kept: Seatbelt starts
    # whatever the paths are. os.path.isdir, not Path.is_dir: behind a closed directory it is False, not an error.
    rules = ["(version 1)", "(allow default)", *_local_rules(connect_port)]
    for raw in deny_read:
        p = Path(os.path.realpath(raw))
        kind = "subpath" if os.path.isdir(p) else "literal"
        rules.append(f"(deny file-read* ({kind} {_sb_str(p)}))")
    ws = Path(os.path.realpath(workspace))
    denied = [Path(os.path.realpath(raw)) for raw in deny_read]
    inside = _inside_denied(allow_read, denied)  # read again: the workspace under a denied directory (~/.operate)
    for a in inside:
        rules.append(f"(allow file-read* (subpath {_sb_str(a)}))")
        # the directories on the way to it can be looked up (stat), not listed or read
        for up in a.parents:
            if any(up == d or up.is_relative_to(d) for d in denied):
                rules.append(f"(allow file-read-metadata (literal {_sb_str(up)}))")
    for p in denied:  # what is denied inside a re-allowed directory (the workspace's .mcp.json) stays denied
        if any(p != a and p.is_relative_to(a) for a in inside):
            rules.append(f"(deny file-read* ({'subpath' if os.path.isdir(p) else 'literal'} {_sb_str(p)}))")
    rules.append('(deny file-write* (subpath "/"))')
    allow = [f"(subpath {_sb_str(os.path.realpath(workspace))})"]
    allow += [f"(subpath {_sb_str(os.path.realpath(p))})" for p in extra_write]
    allow += ['(literal "/dev/null")', '(literal "/dev/tty")', '(subpath "/dev/fd")']
    rules.append("(allow file-write* " + " ".join(allow) + ")")
    for raw in protect or []:  # read-only even under a temp dir, with the dirs above it; the workspace stays writable
        p = Path(os.path.realpath(raw))
        rules.append(f"(deny file-write* (subpath {_sb_str(p)}))")
        rules += [f"(deny file-write* (literal {_sb_str(a)}))" for a in p.parents]
        if ws.is_relative_to(p):
            rules.append(f"(allow file-write* (subpath {_sb_str(ws)}))")
    for p in _write_denied(deny_write):  # a file or a directory, existing or not: subpath covers both
        rules.append(f"(deny file-write* (subpath {_sb_str(p)}))")
    # the workspace directory itself (not what's in it) can't be removed, renamed or replaced, e.g. by a symlink
    # that would make the next session's writable root somewhere else
    rules.append(f"(deny file-write* (literal {_sb_str(ws)}))")
    # Later rules win: a denied path, and every directory above it, can't be renamed or replaced, so a
    # literal-path read denial can't be dodged with `mv .mcp.json x && cat x`.
    for p in denied:
        rules.append(f"(deny file-write* ({'subpath' if os.path.isdir(p) else 'literal'} {_sb_str(p)}))")
        rules += [f"(deny file-write* (literal {_sb_str(a)}))" for a in p.parents]
    if any(ws.is_relative_to(a) for a in inside):  # the workspace inside a denied directory: writable again, and
        # what is denied in it stays denied (written last, these win)
        rules.append(f"(allow file-write* (subpath {_sb_str(ws)}))")
        for p in _write_denied(deny_write):
            rules.append(f"(deny file-write* (subpath {_sb_str(p)}))")
        rules.append(f"(deny file-write* (literal {_sb_str(ws)}))")
        for p in denied:
            if p.is_relative_to(ws):
                rules.append(f"(deny file-write* ({'subpath' if os.path.isdir(p) else 'literal'} {_sb_str(p)}))")
    return "".join(rules)


def _local_rules(connect_port: int | None) -> list[str]:
    """What the commands may use of this computer, files aside (macOS)."""
    port = [] if connect_port is None else [f'(deny network-outbound (remote ip "*:{connect_port}"))']
    return [
        "(deny signal)",
        "(allow signal (target same-sandbox))",
        '(deny file-read* file-write* file-ioctl (regex #"^/dev/ttys[0-9]+$"))',
        "(deny network-outbound (remote unix-socket))",
        f"(allow network-outbound (literal {_sb_str(NAME_LOOKUP_SOCKET)}))",
        *port,
        "(deny mach-lookup job-creation lsopen appleevent-send)",
        f"(allow mach-lookup {' '.join(f'(global-name {_sb_str(s)})' for s in MACH_SERVICES)})",
    ]


def _write_denied(deny_write: list[Path] | None) -> list[Path]:
    """Each path both resolved (what a link points to) and as named (the link itself: its real directory plus its
    name), so a symlinked brief can't be removed and replaced by a file of the agent's own."""
    out: list[Path] = []
    for raw in deny_write or []:
        for p in (Path(os.path.realpath(raw)), Path(os.path.realpath(Path(raw).parent)) / Path(raw).name):
            if p not in out:
                out.append(p)
    return out


def _inside_denied(allow_read: list[Path] | None, denied: list[Path]) -> list[Path]:
    """The re-allowed paths that lie strictly inside a denied directory (the others need no rule)."""
    out = []
    for raw in allow_read or []:
        a = Path(os.path.realpath(raw))
        if any(a != d and a.is_relative_to(d) for d in denied) and a not in out:
            out.append(a)
    return out


def _reachable(p: Path) -> bool:
    """Whether bwrap can mount at p: it exists and this user can reach it (os.access resolves the path as the real
    user, the one bwrap acts as). bwrap stops before the shell starts if it can't reach a mount point ("Can't mkdir
    parents for ...: Permission denied"), so a path the sandboxed shell can't reach, which is denied to it already,
    is left out. A path that doesn't exist is left out too, as before: there is nothing to mount over."""
    return os.path.exists(p) and os.access(p, os.F_OK)  # os.path.exists: False, not an error, behind a closed dir


def _anchor(p: Path, writable: list[Path]) -> Path | None:
    """The directory right below the innermost writable bind that holds p: bound read-only, it can't be renamed, and
    nothing under it can be created, replaced or moved (bind mounts stack; a mount point can't be renamed)."""
    for w in sorted(writable, key=lambda w: len(w.parts), reverse=True):
        if p != w and p.is_relative_to(w):
            return w / p.relative_to(w).parts[0]
    return None


def bwrap_args(
    workspace: Path,
    deny_read: list[Path],
    extra_write: list[Path],
    deny_write: list[Path] | None = None,
    protect: list[Path] | None = None,
    allow_read: list[Path] | None = None,
) -> list[str]:
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    writable = [Path(os.path.realpath(raw)) for raw in extra_write]
    writable = [p for p in writable if _reachable(p)]
    # the temp dir tools use, when it is a directory inside a writable one ($TMPDIR=/tmp/user-1): bound on its own,
    # so it can't be renamed and an anchor is taken below it, never above it (that would make it read-only)
    tmp = Path(os.path.realpath(tempfile.gettempdir()))
    if tmp not in writable and any(tmp.is_relative_to(w) for w in writable):
        writable.append(tmp)
    for p in sorted(writable, key=lambda w: len(w.parts)):  # outer binds first: inner ones stack on top
        args += ["--bind", str(p), str(p)]
    # what lies under a writable temp dir and must not change (the protected root, denied paths and their parents):
    # its topmost directory there goes read-only; the workspace is bound writable again on top
    anchors = []
    for raw in [*(protect or []), *deny_read, *(deny_write or [])]:
        a = _anchor(Path(os.path.realpath(raw)), writable)
        if a is not None and _reachable(a) and a not in anchors:
            anchors.append(a)
            args += ["--ro-bind", str(a), str(a)]
    ws = Path(os.path.realpath(workspace))
    if _reachable(ws):
        args += ["--bind", str(ws), str(ws)]
    for raw in deny_write or []:  # read-only over the writable binds (a path that doesn't exist can't be covered)
        p = Path(os.path.realpath(raw))
        if _reachable(p):
            args += ["--ro-bind", str(p), str(p)]
    denied = [Path(os.path.realpath(raw)) for raw in deny_read]
    inside = [a for a in _inside_denied(allow_read, denied) if _reachable(a)]
    # after the binds: later mounts cover earlier ones, so outer denied paths first, then what lies inside them
    for p in sorted(denied, key=lambda d: len(d.parts)):
        if not _reachable(p):  # the shell can't reach it: denied already, and covering it would stop bwrap
            continue
        if any(p != d and p.is_relative_to(d) for d in denied) and not any(p.is_relative_to(a) for a in inside):
            continue  # under a denied directory's empty tmpfs already (a mount point there can't be made)
        if not os.path.isdir(p):
            args += ["--ro-bind", "/dev/null", str(p)]
            continue
        args += ["--tmpfs", str(p)]  # empty; then read-only: nothing can be written there
        for a in inside:  # the workspace inside it (~/.operate's Connect workspace): bound again, read-only
            if a.is_relative_to(p):
                args += ["--ro-bind", str(a), str(a)]
        if ws.is_relative_to(p) and any(ws.is_relative_to(a) for a in inside) and _reachable(ws):
            args += ["--bind", str(ws), str(ws)]  # and the agent's directory in it writable again
            for raw in deny_write or []:
                q = Path(os.path.realpath(raw))
                if q.is_relative_to(ws) and _reachable(q):
                    args += ["--ro-bind", str(q), str(q)]
        args += ["--remount-ro", str(p)]
    return [*args, "--seccomp", FILTER_FD, "--unshare-pid", "--new-session", "--die-with-parent", "--"]


# Where bwrap_args leaves the filter's descriptor open for launch to fill in. bwrap refuses to start on it as it is,
# so a wrapper started without launch runs nothing.
FILTER_FD = "@filter"

# platform.machine() -> the kernel's name for the architecture, and its numbers for socket and socketpair
_X86_64 = (0xC000003E, 41, 53)
_ARM64 = (0xC00000B7, 198, 199)
_SYSCALLS = {"x86_64": _X86_64, "amd64": _X86_64, "aarch64": _ARM64, "arm64": _ARM64}
_X32_CALLS = 0x40000000  # x86-64's second, 32-bit set of call numbers starts here
_IO_URING_SETUP = 425  # the same on both
_AF_UNIX, _SOCK_STREAM, _SOCK_SEQPACKET, _SOCK_TYPE_MASK = 1, 1, 5, 0xF
_ALLOW, _REFUSE = 0x7FFF0000, 0x00050001  # SECCOMP_RET_ALLOW; SECCOMP_RET_ERRNO with EPERM


def local_socket_filter(machine: str) -> bytes:
    """The seccomp filter (classic BPF) for platform.machine(): local (Unix) sockets, io_uring and 32-bit calls get
    EPERM, everything else runs. Raises SandboxUnavailable for a machine it doesn't know."""
    if machine.lower() not in _SYSCALLS:
        raise SandboxUnavailable(
            f"no OS sandbox on this processor type ({machine or 'unknown'}): it supports x86-64 and ARM64; {NONE_HINT}"
        )
    arch, socket_call, socketpair_call = _SYSCALLS[machine.lower()]
    load, mask, equal, at_least, ret = 0x20, 0x54, 0x15, 0x35, 0x06  # BPF: LD|W|ABS, ALU|AND, JMP|JEQ, JMP|JGE, RET
    nr, arch_at, arg0, arg1 = 0, 4, 16, 24  # offsets in struct seccomp_data
    # (op, jump if true, jump if false, k); a jump counts the instructions it skips
    program = [
        (load, 0, 0, arch_at),
        (equal, 0, 13, arch),
        (load, 0, 0, nr),
        (at_least, 11, 0, _X32_CALLS),
        (equal, 10, 0, _IO_URING_SETUP),
        (equal, 2, 0, socket_call),
        (equal, 3, 0, socketpair_call),
        (ret, 0, 0, _ALLOW),
        (load, 0, 0, arg0),  # socket
        (equal, 5, 4, _AF_UNIX),
        (load, 0, 0, arg1),  # socketpair: connected for good, unlike a datagram pair, which can be pointed elsewhere
        (mask, 0, 0, _SOCK_TYPE_MASK),
        (equal, 1, 0, _SOCK_STREAM),
        (equal, 0, 1, _SOCK_SEQPACKET),
        (ret, 0, 0, _ALLOW),
        (ret, 0, 0, _REFUSE),
    ]
    return b"".join(struct.pack("<HBBI", *step) for step in program)


@contextlib.contextmanager
def launch(wrapper: list[str]) -> Iterator[tuple[list[str], tuple[int, ...]]]:
    """The argv to start with `wrapper`, and the descriptors to pass (Popen's pass_fds). bubblewrap reads its filter
    from one, once, so every start needs its own."""
    if FILTER_FD not in wrapper:
        yield wrapper, ()
        return
    with os.fdopen(os.memfd_create("filter"), "w+b", buffering=0) as f:
        f.write(local_socket_filter(platform.machine()))
        f.seek(0)
        yield [str(f.fileno()) if a == FILTER_FD else a for a in wrapper], (f.fileno(),)


def wrapper_for(
    workspace: Path,
    deny_read: list[Path] | None = None,
    extra_write: list[Path] | None = None,
    mode: str = "auto",
    deny_write: list[Path] | None = None,
    protect: list[Path] | None = None,
    allow_read: list[Path] | None = None,
    connect_port: int | None = None,
) -> tuple[list[str], str]:
    """Return (argv prefix, description). mode: auto | none | seatbelt | bwrap. Start the prefix through launch().

    auto is Seatbelt on macOS and bubblewrap on Linux; where neither runs it raises SandboxUnavailable rather than
    run the shell unsandboxed. Only mode none returns no wrapper.

    workspace is the one directory the shell may write (besides temp dirs); protect are directories
    (the Connect workspace root around it) that stay read-only, with everything under them but the workspace and
    the directories above them, even under a temp dir; deny_write are paths it may not write even where it
    otherwise could; deny_read are paths it may neither read nor write; allow_read are directories inside a denied
    one that are read again (the Connect workspace inside ~/.operate), with what's denied inside them still denied;
    connect_port is refused to the commands on macOS."""
    deny = [*DEFAULT_DENY_READ, *(deny_read or [])]
    write = [*DEFAULT_EXTRA_WRITE, *(extra_write or [])]
    deny_write = [*DEFAULT_DENY_WRITE, *(deny_write or [])]
    kind = resolve(mode)
    if kind == SEATBELT:
        return [
            "sandbox-exec",
            "-p",
            seatbelt_profile(workspace, deny, write, deny_write, protect, allow_read, connect_port),
        ], SEATBELT
    if kind == BWRAP:
        return bwrap_args(workspace, deny, write, deny_write, protect, allow_read), BWRAP
    return [], "no sandbox (requested)"


def resolve(mode: str = "auto") -> str | None:
    """The sandbox `mode` runs here: SEATBELT, BWRAP, or None for mode none. Raises SandboxUnavailable where no
    sandbox can run, so a caller can check before it starts anything (the broker, the .mcp.json shim)."""
    if mode == "none":
        return None
    if mode in ("auto", "seatbelt") and platform.system() == "Darwin" and shutil.which("sandbox-exec"):
        return SEATBELT
    if mode in ("auto", "bwrap") and platform.system() == "Linux" and shutil.which("bwrap"):
        local_socket_filter(platform.machine())  # raises on a processor type it doesn't know
        return BWRAP
    if mode in ("seatbelt", "bwrap"):
        raise SandboxUnavailable(f"{mode} sandbox requested but it is not available on this machine")
    raise SandboxUnavailable(unavailable_message())


class SandboxUnavailable(RuntimeError):
    """There is no OS sandbox to run the shell in for --sandbox auto, seatbelt or bwrap: the agent doesn't start."""


NONE_HINT = "or pass --sandbox none to run without a sandbox (the broker policy is then the only guard)"


def unavailable_message() -> str:
    """One line for --sandbox auto with no sandbox here: what's missing, how to get it, and how to opt out."""
    system = platform.system()
    if system == "Linux":
        return (
            "no OS sandbox: bubblewrap (bwrap) is not installed; install it (e.g. `sudo apt-get install bubblewrap` "
            f"or `sudo dnf install bubblewrap`), {NONE_HINT}"
        )
    if system == "Darwin":
        return f"no OS sandbox: sandbox-exec (macOS Seatbelt) was not found on PATH; {NONE_HINT}"
    if system == "Windows":
        return f"no OS sandbox on native Windows: run olas-ocb-agent in WSL2 with bubblewrap installed, {NONE_HINT}"
    return f"no OS sandbox on {system or 'this system'}: auto supports macOS Seatbelt and Linux bubblewrap; {NONE_HINT}"
