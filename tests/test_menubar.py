"""Tests for the menu bar menu model and the backend hooks it uses.

menubar.py is plain Python; the AppKit glue (_menubar_mac.py) is only
exercised by hand on a Mac.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from mynah import webui
from mynah.backend import MynahBackend
from mynah.config import Config
from mynah.menubar import (
    RECENT_LIMIT,
    build_menu,
    format_elapsed,
    status_icon,
    status_title,
    transcript_path_for,
)


def _state(**kw) -> dict:
    base = {
        "configured": True, "whisperxAvailable": True,
        "connected": False, "connecting": False, "participants": [],
        "recording": False, "starting": False, "stopping": False,
        "recordingStartedAt": None, "transcribing": False,
        "status": "Ready", "recordings": [],
    }
    base.update(kw)
    return base


def _flat(items):
    for it in items:
        yield it
        yield from _flat(it.children)


def _by_title(items, title):
    return next(it for it in _flat(items) if it.title == title)


def _titles(items):
    return [it.title for it in items if not it.separator]


class TestStatus:
    @pytest.mark.parametrize("secs,text", [(0, "00:00"), (65, "01:05"), (3725, "1:02:05"), (-3, "00:00")])
    def test_format_elapsed(self, secs, text) -> None:
        assert format_elapsed(secs) == text

    def test_title_only_while_recording(self) -> None:
        assert status_title(_state(connected=True)) == ""
        assert status_title(_state(recording=True, recordingStartedAt=100.0), now=172.0) == "01:12"

    @pytest.mark.parametrize("kw,icon", [
        ({}, "idle"),
        ({"connected": True}, "connected"),
        ({"connecting": True}, "busy"),
        ({"connected": True, "transcribing": True}, "busy"),
        ({"connected": True, "starting": True}, "recording"),
        ({"connected": True, "recording": True}, "recording"),
        ({"connected": True, "stopping": True}, "recording"),
    ])
    def test_icon(self, kw, icon) -> None:
        assert status_icon(_state(**kw)) == icon


class TestConnectionAndRecording:
    def test_disconnected(self) -> None:
        m = build_menu(_state())
        assert _by_title(m, "Connect to Discord").action == "connect"
        start = _by_title(m, "Start Recording…")
        assert start.action == "start" and start.enabled is False
        assert "Stop Recording" not in _titles(m)

    def test_not_configured_points_to_settings(self) -> None:
        m = build_menu(_state(configured=False))
        assert _by_title(m, "Set Up Discord in Settings…").action == "settings"
        assert "Connect to Discord" not in _titles(m)

    def test_connecting(self) -> None:
        assert _by_title(build_menu(_state(connecting=True)), "Connecting to Discord…").enabled is False

    def test_connected_can_start(self) -> None:
        m = build_menu(_state(connected=True, participants=["a", "b"]))
        assert _by_title(m, "Connected to Discord — 2 in call").enabled is False
        assert _by_title(m, "Start Recording…").enabled is True

    def test_recording_offers_stop_only(self) -> None:
        m = build_menu(_state(connected=True, recording=True, recordingStartedAt=0.0), now=61.0)
        assert _by_title(m, "Recording — 01:01").enabled is False
        assert _by_title(m, "Stop Recording").action == "stop"
        assert "Start Recording…" not in _titles(m)

    @pytest.mark.parametrize("kw,title", [
        ({"starting": True}, "Starting Recording…"),
        ({"stopping": True}, "Saving Recording…"),
    ])
    def test_transitions_are_not_clickable(self, kw, title) -> None:
        m = build_menu(_state(connected=True, **kw))
        assert _by_title(m, title).enabled is False
        assert "Stop Recording" not in _titles(m) and "Start Recording…" not in _titles(m)

    def test_always_has_open_settings_quit(self) -> None:
        m = build_menu(_state())
        assert _titles(m)[0] == "Open Mynah"
        assert _by_title(m, "Settings…").action == "settings"
        assert _titles(m)[-1] == "Quit Mynah" and m[-1].action == "quit"


class TestRecordings:
    def _recs(self, tmp_path: Path, n: int, transcribed=()):
        recs = []
        for i in range(n):
            p = tmp_path / f"discord_2026121{i % 10}_10000{i % 10}_{i}_audio.wav"
            p.write_bytes(b"")
            if i in transcribed:
                transcript_path_for(str(p)).write_text("x")
            recs.append({"label": f"Call {i}  —  2026-12-1{i % 10} 10:00", "path": str(p)})
        return recs

    def test_transcript_path_matches_transcription_output(self) -> None:
        assert transcript_path_for("/r/discord_1_audio.wav") == Path("/r/discord_1_audio_transcript.txt")

    def test_no_recordings(self) -> None:
        m = build_menu(_state())
        assert _by_title(m, "Recent Recordings").enabled is False
        assert "Transcribe Latest Recording" not in _titles(m)

    def test_latest_and_submenu(self, tmp_path) -> None:
        recs = self._recs(tmp_path, 2, transcribed={1})
        m = build_menu(_state(recordings=recs))
        assert _by_title(m, "Transcribe Latest Recording").action == f"transcribe:{recs[0]['path']}"
        sub = _by_title(m, "Recent Recordings").children
        assert [s.title for s in sub] == ["Call 0 — 2026-12-10 10:00", "✓ Call 1 — 2026-12-11 10:00"]
        assert [c.title for c in sub[0].children] == ["Transcribe", "Show in Finder"]
        assert [c.title for c in sub[1].children] == ["Transcribe Again", "Open Transcript", "Show in Finder"]
        assert sub[1].children[1].action == f"transcript:{recs[1]['path']}"
        assert sub[1].children[2].action == f"reveal:{recs[1]['path']}"

    def test_limited_to_recent(self, tmp_path) -> None:
        m = build_menu(_state(recordings=self._recs(tmp_path, RECENT_LIMIT + 3)))
        assert len(_by_title(m, "Recent Recordings").children) == RECENT_LIMIT

    def test_transcribing_disables_transcribe(self, tmp_path) -> None:
        m = build_menu(_state(recordings=self._recs(tmp_path, 1), transcribing=True))
        assert _by_title(m, "Transcribing…").enabled is False
        assert "Transcribe Latest Recording" not in _titles(m)
        assert _by_title(m, "Transcribe").enabled is False

    def test_no_whisperx_disables_transcribe(self, tmp_path) -> None:
        m = build_menu(_state(recordings=self._recs(tmp_path, 1), whisperxAvailable=False))
        assert _by_title(m, "Transcribe Latest Recording").enabled is False

    def test_last_transcript_item(self) -> None:
        m = build_menu(_state(), last_transcript="/r/x_audio_transcript.txt")
        item = _by_title(m, "Open Last Transcript (x_audio_transcript.txt)")
        assert item.action == "transcript-file:/r/x_audio_transcript.txt"


class TestBackendHooks:
    def test_listeners_get_events_but_not_log_lines(self) -> None:
        b = MynahBackend(Config())
        seen = []
        b.add_listener(lambda e, p: seen.append(e))
        b._emit_state()
        b._emit_event("transcribed", {"path": "/x"})
        b._push_log("hello", "INFO")
        assert seen == ["state", "transcribed"]

    def test_failing_listener_does_not_break_emit(self) -> None:
        b = MynahBackend(Config())
        seen = []

        def boom(e, p):
            raise RuntimeError("x")

        b.add_listener(boom)
        b.add_listener(lambda e, p: seen.append(e))
        b._emit_state()
        assert seen == ["state"]

    def test_close_hides_when_menu_bar_present(self) -> None:
        b = MynahBackend(Config())
        hidden = []
        b.hide_on_close = lambda: hidden.append(True)
        assert b._on_window_closing() is False
        assert hidden == [True]

    def test_close_quits_without_menu_bar(self) -> None:
        b = MynahBackend(Config())
        assert b._on_window_closing() is True

    def test_quit_requested_closes_even_with_menu_bar(self) -> None:
        b = MynahBackend(Config())
        b.hide_on_close = lambda: pytest.fail("should not hide")
        b._closing = True
        assert b._on_window_closing() is True


class TestSystemAppearance:
    def _foundation(self, style):
        defaults = types.SimpleNamespace(stringForKey_=lambda key: style)
        ns = types.SimpleNamespace(standardUserDefaults=lambda: defaults)
        return types.SimpleNamespace(NSUserDefaults=ns)

    @pytest.mark.parametrize("style,dark", [("Dark", True), (None, False)])
    def test_macos(self, monkeypatch, style, dark) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setitem(sys.modules, "Foundation", self._foundation(style))
        assert webui.system_prefers_dark() is dark

    def test_unknown_defaults_to_dark(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        assert webui.system_prefers_dark() is True

    def test_backgrounds_match_css(self) -> None:
        css = (Path(webui.__file__).parent / "web" / "app.css").read_text(encoding="utf-8")
        assert f"--bg: {webui._DARK_BG};" in css
        assert f"--bg: {webui._LIGHT_BG};" in css
