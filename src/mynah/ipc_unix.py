"""Discord IPC over a Unix domain socket (macOS).

On Windows, Discord's local RPC lives on a named pipe
(``\\\\.\\pipe\\discord-ipc-N``, see rpc.py). On macOS (and Linux) the
same protocol runs over a Unix socket called ``discord-ipc-N`` in the
user's temp directory (``$TMPDIR`` on macOS, ``$XDG_RUNTIME_DIR`` on
Linux). The framing is identical, so rpc.py only swaps the transport.

Peer verification
-----------------
Same threat model as the Windows pipe check in
`DiscordRPC._verify_pipe_peer`: a same-user process could create
``discord-ipc-0`` before Discord does and receive our OAuth code and
tokens. Before using a socket we:

1. Resolve the peer PID from the kernel (``LOCAL_PEERPID`` on macOS).
2. Resolve that PID's executable path (``proc_pidpath``) and require
   it to live inside a ``Discord*.app`` bundle — a cheap pre-filter
   that gives clear errors for obvious squatters.
3. Ask ``codesign`` to verify the *running process* (by PID, so the
   kernel's view of the loaded code is checked, not a file on disk
   that could be swapped) against a requirement pinned to Discord's
   Apple Developer team ID and Apple's anchor.

Note that the socket is served by Discord's renderer helper
(``Discord Helper (Renderer).app`` nested inside ``Discord.app``), not
the main binary; both carry Discord's team signature.

Linux has the transport but no signature check, so verification fails
closed there with an explicit message.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import socket
import struct
import subprocess
import sys
from typing import Callable, Optional

# Discord, Inc.'s Apple Developer team ID ("Developer ID Application:
# Discord, Inc. (53Q6R32WPB)"). Pinning the team ID, not a name string,
# is what makes the requirement unforgeable: Apple issues each team ID
# to exactly one developer account.
DISCORD_TEAM_ID = "53Q6R32WPB"
CODE_REQUIREMENT = (
    f'anchor apple generic and certificate leaf[subject.OU] = "{DISCORD_TEAM_ID}"'
)
_CODESIGN = "/usr/bin/codesign"  # absolute: never resolve through PATH

# Stable, Canary, PTB and Development bundles. Discord's updater runs
# the app from ~/Library/Application Support/discord/app-X.Y.Z/Discord.app
# as well as /Applications/Discord.app, so the bundle *name* is checked,
# not its location — the signature check is the real gate.
_DISCORD_BUNDLE_RE = re.compile(r"^discord( canary| ptb| development)?\.app$", re.IGNORECASE)

# macOS <sys/un.h>: SOL_LOCAL / LOCAL_PEERPID (not exposed by `socket`).
_SOL_LOCAL = 0
_LOCAL_PEERPID = 0x002
_PROC_PIDPATHINFO_MAXSIZE = 4096


class PeerRejected(Exception):
    """The socket's server process could not be verified as Discord."""


def socket_dirs(env: Optional[dict] = None) -> list[str]:
    """Directories Discord may create its IPC socket in, in lookup order."""
    env = os.environ if env is None else env
    dirs: list[str] = []
    for key in ("XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP"):
        value = env.get(key)
        if value and value not in dirs:
            dirs.append(value)
    if "/tmp" not in dirs:
        dirs.append("/tmp")
    return dirs


def socket_paths(env: Optional[dict] = None) -> list[str]:
    """``discord-ipc-0..9`` in every candidate directory, index-major
    (matching the Windows pipe scan order)."""
    dirs = socket_dirs(env)
    return [os.path.join(d, f"discord-ipc-{i}") for i in range(10) for d in dirs]


def connect(path: str) -> Optional[socket.socket]:
    """Connect to the socket at `path`, or return None if nothing listens."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(path)
    except OSError:
        sock.close()
        return None
    return sock


def peer_pid(sock: socket.socket) -> int:
    if sys.platform == "darwin":
        raw = sock.getsockopt(_SOL_LOCAL, _LOCAL_PEERPID, struct.calcsize("i"))
        return struct.unpack("i", raw)[0]
    if sys.platform.startswith("linux"):
        raw = sock.getsockopt(
            socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"),
        )
        return struct.unpack("3i", raw)[0]
    raise OSError(f"peer PID lookup is not supported on {sys.platform}")


def process_image_path(pid: int) -> str:
    if sys.platform == "darwin":
        libproc = ctypes.CDLL(ctypes.util.find_library("proc") or "libproc.dylib")
        buf = ctypes.create_string_buffer(_PROC_PIDPATHINFO_MAXSIZE)
        n = libproc.proc_pidpath(pid, buf, _PROC_PIDPATHINFO_MAXSIZE)
        if n <= 0:
            raise OSError(f"proc_pidpath({pid}) failed")
        return buf.value.decode("utf-8", errors="replace")
    if sys.platform.startswith("linux"):
        return os.readlink(f"/proc/{pid}/exe")
    raise OSError(f"process path lookup is not supported on {sys.platform}")


def check_image_path(path: str) -> None:
    """Pre-filter: the peer executable must live inside a Discord bundle."""
    if not any(_DISCORD_BUNDLE_RE.match(part) for part in path.split("/")):
        raise PeerRejected(f"Refusing peer: {path!r} is not inside a Discord app bundle.")


def verify_signed_by_discord(
    pid: int,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> None:
    """Require the running process `pid` to be signed by Discord's team."""
    try:
        result = run(
            [_CODESIGN, "--verify", f"-R={CODE_REQUIREMENT}", str(pid)],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise PeerRejected(f"Refusing peer: could not run codesign ({e}).") from e
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise PeerRejected(
            f"Refusing peer: process {pid} is not signed by Discord "
            f"(codesign exit {result.returncode}: {detail})."
        )


def verify_peer(sock: socket.socket) -> str:
    """Verify the socket's server is Discord; return its executable path.

    Fails closed: anything that cannot be checked raises PeerRejected.
    """
    try:
        pid = peer_pid(sock)
        image = process_image_path(pid)
    except OSError as e:
        raise PeerRejected(f"Refusing peer: could not identify it ({e}).") from e
    check_image_path(image)
    if sys.platform != "darwin":
        raise PeerRejected(
            "Refusing peer: Discord signature verification is only "
            f"implemented on macOS and Windows, not {sys.platform}."
        )
    verify_signed_by_discord(pid)
    return image
