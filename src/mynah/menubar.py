"""What the menu bar menu shows, as plain data.

The macOS glue (_menubar_mac.py) turns this into an NSStatusItem menu;
keeping the decisions here (which items exist, which are enabled, their
labels) means they can be tested anywhere, without AppKit.

Inputs are the backend's `get_state()` dict plus a little menu-only
state (the last transcript written). Each actionable item carries an
action string the glue dispatches on:

  open, settings, connect, start, stop, open-folder, quit,
  transcribe:<path>, transcript:<path>, reveal:<path>   (<path> = a
      recording's audio file, from the backend's own recordings index)
  transcript-file:<path>   (a transcript the backend reported writing)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# Most recordings listed in the Recent Recordings submenu.
RECENT_LIMIT = 10


@dataclass
class MenuItem:
    title: str = ""
    action: Optional[str] = None
    enabled: bool = True
    children: list["MenuItem"] = field(default_factory=list)
    separator: bool = False


SEPARATOR = MenuItem(separator=True)


def format_elapsed(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def status_title(state: dict, now: Optional[float] = None) -> str:
    """Text next to the menu bar icon: elapsed time while recording."""
    if state.get("recording") and state.get("recordingStartedAt") is not None:
        now = time.time() if now is None else now
        return format_elapsed(now - state["recordingStartedAt"])
    return ""


def status_icon(state: dict) -> str:
    """Which icon to show: 'recording', 'busy', 'connected' or 'idle'."""
    if state.get("recording") or state.get("starting") or state.get("stopping"):
        return "recording"
    if state.get("transcribing") or state.get("connecting"):
        return "busy"
    if state.get("connected"):
        return "connected"
    return "idle"


def transcript_path_for(audio_path: str) -> Path:
    """Where transcription.transcribe() writes the transcript."""
    p = Path(audio_path)
    return p.parent / f"{p.stem}_transcript.txt"


def _connection_items(state: dict) -> list[MenuItem]:
    if state.get("connected"):
        people = state.get("participants") or []
        title = "Connected to Discord"
        if people:
            title += f" — {len(people)} in call"
        return [MenuItem(title, enabled=False)]
    if state.get("connecting"):
        return [MenuItem("Connecting to Discord…", enabled=False)]
    if not state.get("configured"):
        # No client ID yet: connecting would only fail; Settings is
        # where to fix it.
        return [MenuItem("Set Up Discord in Settings…", "settings")]
    return [MenuItem("Connect to Discord", "connect")]


def _recording_items(state: dict, now: Optional[float]) -> list[MenuItem]:
    if state.get("stopping"):
        return [MenuItem("Saving Recording…", enabled=False)]
    if state.get("starting"):
        return [MenuItem("Starting Recording…", enabled=False)]
    if state.get("recording"):
        return [
            MenuItem(f"Recording — {status_title(state, now)}", enabled=False),
            MenuItem("Stop Recording", "stop"),
        ]
    return [MenuItem("Start Recording…", "start", enabled=bool(state.get("connected")))]


def _recent_items(state: dict) -> list[MenuItem]:
    recordings = list(state.get("recordings") or [])[:RECENT_LIMIT]
    can_transcribe = bool(state.get("whisperxAvailable")) and not state.get("transcribing")
    items: list[MenuItem] = []
    if state.get("transcribing"):
        items.append(MenuItem("Transcribing…", enabled=False))
    elif recordings:
        latest = recordings[0]
        items.append(MenuItem(
            "Transcribe Latest Recording", f"transcribe:{latest['path']}",
            enabled=can_transcribe,
        ))
    submenu: list[MenuItem] = []
    for rec in recordings:
        path = rec["path"]
        has_transcript = transcript_path_for(path).is_file()
        children = [
            MenuItem(
                "Transcribe Again" if has_transcript else "Transcribe",
                f"transcribe:{path}", enabled=can_transcribe,
            ),
        ]
        if has_transcript:
            children.append(MenuItem("Open Transcript", f"transcript:{path}"))
        children.append(MenuItem("Show in Finder", f"reveal:{path}"))
        label = " ".join(str(rec.get("label") or Path(path).name).split())
        if has_transcript:
            label = f"✓ {label}"
        submenu.append(MenuItem(label, children=children))
    items.append(MenuItem(
        "Recent Recordings", children=submenu, enabled=bool(submenu),
    ))
    return items


def build_menu(
    state: dict,
    last_transcript: Optional[str] = None,
    now: Optional[float] = None,
) -> list[MenuItem]:
    items: list[MenuItem] = [MenuItem("Open Mynah", "open"), SEPARATOR]
    items += _connection_items(state)
    items += _recording_items(state, now)
    items.append(SEPARATOR)
    items += _recent_items(state)
    if last_transcript:
        items.append(MenuItem(
            f"Open Last Transcript ({Path(last_transcript).name})",
            f"transcript-file:{last_transcript}",
        ))
    items.append(MenuItem("Open Recordings Folder", "open-folder"))
    items += [SEPARATOR, MenuItem("Settings…", "settings"), SEPARATOR]
    items.append(MenuItem("Quit Mynah", "quit"))
    return items
