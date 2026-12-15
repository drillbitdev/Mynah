"""Tests for the macOS (Unix socket) Discord IPC transport and the
other macOS launch fixes."""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from mynah import ipc_unix
from mynah.rpc import DiscordRPC, RpcError, _PipeReadIdle

unix_only = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="needs AF_UNIX")


# ---------------------------------------------------------------- ipc_unix


class TestSocketPaths:
    def test_dirs_in_order_without_duplicates(self) -> None:
        env = {"XDG_RUNTIME_DIR": "/run/user/1", "TMPDIR": "/var/t", "TMP": "/var/t"}
        assert ipc_unix.socket_dirs(env) == ["/run/user/1", "/var/t", "/tmp"]

    def test_tmp_always_last_fallback(self) -> None:
        assert ipc_unix.socket_dirs({}) == ["/tmp"]

    def test_paths_are_index_major(self) -> None:
        paths = ipc_unix.socket_paths({"TMPDIR": "/var/t"})
        assert paths[:3] == [
            "/var/t/discord-ipc-0", "/tmp/discord-ipc-0", "/var/t/discord-ipc-1",
        ]
        assert len(paths) == 20


class TestCheckImagePath:
    @pytest.mark.parametrize("path", [
        "/Applications/Discord.app/Contents/MacOS/Discord",
        "/Users/x/Library/Application Support/discord/app-0.0.427/Discord.app/"
        "Contents/Frameworks/Discord Helper (Renderer).app/Contents/MacOS/"
        "Discord Helper (Renderer)",
        "/Applications/Discord Canary.app/Contents/MacOS/Discord Canary",
        "/Applications/Discord PTB.app/Contents/MacOS/Discord PTB",
    ])
    def test_discord_bundles_accepted(self, path: str) -> None:
        ipc_unix.check_image_path(path)

    @pytest.mark.parametrize("path", [
        "/usr/bin/python3",
        "/tmp/Discord",
        "/Applications/NotDiscord.app/Contents/MacOS/Discord",
        "/Applications/Discord.app.evil/Contents/MacOS/Discord",
    ])
    def test_others_rejected(self, path: str) -> None:
        with pytest.raises(ipc_unix.PeerRejected):
            ipc_unix.check_image_path(path)


class TestVerifySignedByDiscord:
    def _run(self, returncode: int, stderr: str = ""):
        calls = []

        def run(args, **kw):
            calls.append(args)
            return subprocess.CompletedProcess(args, returncode, "", stderr)
        return run, calls

    def test_passes_pid_and_team_requirement(self) -> None:
        run, calls = self._run(0)
        ipc_unix.verify_signed_by_discord(1234, run=run)
        args = calls[0]
        assert args[0] == "/usr/bin/codesign"
        assert args[-1] == "1234"
        assert 'leaf[subject.OU] = "53Q6R32WPB"' in args[2]
        assert "anchor apple generic" in args[2]

    def test_failure_rejects(self) -> None:
        run, _ = self._run(3, "code failed to satisfy specified code requirement(s)")
        with pytest.raises(ipc_unix.PeerRejected, match="not signed by Discord"):
            ipc_unix.verify_signed_by_discord(1234, run=run)

    def test_codesign_missing_rejects(self) -> None:
        def run(*a, **kw):
            raise FileNotFoundError("codesign")
        with pytest.raises(ipc_unix.PeerRejected, match="could not run codesign"):
            ipc_unix.verify_signed_by_discord(1234, run=run)


@unix_only
@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="peer PID lookup")
class TestVerifyPeerRealSocket:
    def test_peer_pid_is_this_process(self) -> None:
        a, b = socket.socketpair(socket.AF_UNIX)
        try:
            assert ipc_unix.peer_pid(a) == os.getpid()
        finally:
            a.close()
            b.close()

    def test_non_discord_peer_rejected(self) -> None:
        # The peer of a socketpair is this Python process: not Discord.
        a, b = socket.socketpair(socket.AF_UNIX)
        try:
            with pytest.raises(ipc_unix.PeerRejected):
                ipc_unix.verify_peer(a)
        finally:
            a.close()
            b.close()


# ---------------------------------------------------------- rpc transport


def _frame(opcode: int, payload: dict) -> bytes:
    data = json.dumps(payload).encode()
    return struct.pack("<II", opcode, len(data)) + data


@pytest.fixture
def unix_rpc(monkeypatch: pytest.MonkeyPatch):
    """A DiscordRPC whose transport is one end of a socketpair."""
    monkeypatch.setattr(sys, "platform", "darwin")
    ours, theirs = socket.socketpair()
    rpc = DiscordRPC("client_id")
    rpc.pipe = ours
    rpc._SOCKET_MID_FRAME_TIMEOUT = 0.5
    yield rpc, theirs
    rpc.close()
    theirs.close()


class TestUnixTransport:
    def test_write_sends_framed_json(self, unix_rpc) -> None:
        rpc, peer = unix_rpc
        rpc._write(DiscordRPC.HANDSHAKE, {"v": 1})
        assert peer.recv(1024) == _frame(DiscordRPC.HANDSHAKE, {"v": 1})

    def test_read_frame_roundtrip(self, unix_rpc) -> None:
        rpc, peer = unix_rpc
        peer.sendall(_frame(DiscordRPC.FRAME, {"evt": "READY"}))
        opcode, raw = rpc._read_frame(deadline=time.time() + 2)
        assert opcode == DiscordRPC.FRAME
        assert json.loads(raw) == {"evt": "READY"}

    def test_frame_split_across_sends(self, unix_rpc) -> None:
        rpc, peer = unix_rpc
        data = _frame(DiscordRPC.FRAME, {"x": "y" * 100})

        def dribble() -> None:
            for i in range(0, len(data), 7):
                peer.sendall(data[i:i + 7])
                time.sleep(0.005)
        t = threading.Thread(target=dribble)
        t.start()
        opcode, raw = rpc._read_frame(deadline=time.time() + 2)
        t.join()
        assert json.loads(raw) == {"x": "y" * 100}

    def test_idle_deadline_raises_idle(self, unix_rpc) -> None:
        rpc, _ = unix_rpc
        with pytest.raises(_PipeReadIdle):
            rpc._read_frame(deadline=time.time() + 0.05)

    def test_idle_does_not_drop_a_started_frame(self, unix_rpc) -> None:
        """A deadline passing mid-frame must not lose bytes: the reader
        keeps reading the frame rather than raising idle."""
        rpc, peer = unix_rpc
        data = _frame(DiscordRPC.FRAME, {"k": "v"})
        peer.sendall(data[:3])

        def finish() -> None:
            time.sleep(0.15)
            peer.sendall(data[3:])
        t = threading.Thread(target=finish)
        t.start()
        opcode, raw = rpc._read_frame(deadline=time.time() + 0.05)
        t.join()
        assert json.loads(raw) == {"k": "v"}

    def test_stall_mid_frame_is_fatal(self, unix_rpc) -> None:
        rpc, peer = unix_rpc
        peer.sendall(_frame(DiscordRPC.FRAME, {"k": "v"})[:10])
        with pytest.raises(RpcError, match="stalled"):
            rpc._read_frame(deadline=time.time() + 0.05)

    def test_peer_close_is_fatal(self, unix_rpc) -> None:
        rpc, peer = unix_rpc
        peer.close()
        with pytest.raises(RpcError):
            rpc._read_frame(deadline=time.time() + 1)

    def test_oversized_frame_refused(self, unix_rpc) -> None:
        rpc, peer = unix_rpc
        peer.sendall(struct.pack("<II", DiscordRPC.FRAME, 1 << 30))
        with pytest.raises(RpcError, match="oversized"):
            rpc._read_frame(deadline=time.time() + 1)

    def test_close_releases_socket(self, unix_rpc) -> None:
        rpc, _ = unix_rpc
        sock = rpc.pipe
        rpc.close()
        assert rpc.pipe is None
        assert sock.fileno() == -1


class TestOpenUnixSocket:
    @pytest.fixture(autouse=True)
    def _darwin(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")

    def _socks(self, monkeypatch, outcomes: dict):
        """outcomes: path -> None (nothing listening) | "ok" | "reject"."""
        made: dict = {}

        def connect(path):
            if outcomes.get(path) is None:
                return None
            a, b = socket.socketpair()
            made[path] = (a, b)
            return a

        def verify(sock):
            path = next(p for p, (a, _) in made.items() if a is sock)
            if outcomes[path] == "reject":
                raise ipc_unix.PeerRejected(f"squatter on {path}")
            return "/Applications/Discord.app/Contents/MacOS/Discord"

        monkeypatch.setattr(ipc_unix, "socket_paths", lambda: list(outcomes))
        monkeypatch.setattr(ipc_unix, "connect", connect)
        monkeypatch.setattr(ipc_unix, "verify_peer", verify)
        return made

    def test_nothing_listening_returns_false(self, monkeypatch) -> None:
        self._socks(monkeypatch, {"/t/discord-ipc-0": None})
        rpc = DiscordRPC("c")
        assert rpc._open_pipe() is False
        assert rpc.pipe is None

    def test_skips_squatter_and_uses_next(self, monkeypatch) -> None:
        made = self._socks(monkeypatch, {
            "/t/discord-ipc-0": "reject", "/t/discord-ipc-1": "ok",
        })
        rpc = DiscordRPC("c")
        assert rpc._open_pipe() is True
        assert rpc.pipe is made["/t/discord-ipc-1"][0]
        assert made["/t/discord-ipc-0"][0].fileno() == -1  # rejected one closed
        rpc.close()

    def test_only_squatters_raises(self, monkeypatch) -> None:
        self._socks(monkeypatch, {"/t/discord-ipc-0": "reject"})
        rpc = DiscordRPC("c")
        with pytest.raises(RpcError, match="squatter"):
            rpc._open_pipe()
        assert rpc.pipe is None


# ------------------------------------------------------------ launch fixes


class TestPlatformLaunch:
    def test_webview_backend_forced_only_on_windows(self, monkeypatch) -> None:
        from mynah import webui
        monkeypatch.setattr(sys, "platform", "win32")
        assert webui._webview_gui() == "edgechromium"
        monkeypatch.setattr(sys, "platform", "darwin")
        assert webui._webview_gui() is None

    def test_mac_crash_log_fallback(self, monkeypatch) -> None:
        from mynah import app
        monkeypatch.setattr(sys, "platform", "darwin")
        paths = app._candidate_crash_log_paths()
        assert paths[-1] == Path.home() / "Library" / "Logs" / "Mynah" / "crash.log"

    def test_open_path_uses_open_on_mac(self, monkeypatch) -> None:
        from mynah import app
        calls = []
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(subprocess, "Popen", lambda args: calls.append(args))
        app._open_path(Path("/tmp/crash.log"))
        assert calls == [["open", "/tmp/crash.log"]]
