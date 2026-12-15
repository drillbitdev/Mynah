"""Mynah's macOS menu bar item (NSStatusItem).

Runs inside pywebview's Cocoa event loop, so it needs no event loop of
its own. What the menu contains is decided in menubar.py; this module
only draws it and carries out the chosen action.

Threading: AppKit must be used on the main thread, and backend methods
must NOT be called there: they push state to the page with
window.evaluate_js, which on Cocoa waits for the main thread and would
deadlock. So menu actions run backend calls on a worker thread, and
backend events reach AppKit through AppHelper.callAfter.

The window: closing it hides it and Mynah keeps running (recording
included) in the menu bar; the Dock icon shows only while the window is
open. Quit Mynah in the menu, or Cmd-Q, quits.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import AppKit
import Foundation
import objc
from PyObjCTools import AppHelper

from .menubar import MenuItem, build_menu, status_icon, status_title, transcript_path_for
from .uicore import CONSENT_DIALOG_TEXT

log = logging.getLogger(__name__)

# SF Symbols (macOS 11+), drawn as template images so they follow the
# menu bar's light/dark appearance by themselves.
_ICONS = {
    "idle": "waveform",
    "connected": "waveform.circle",
    "busy": "hourglass",
    "recording": "record.circle.fill",
}
# Mynah's icon for dialogs: the process is a Python interpreter, so
# AppKit's default dialog icon isn't Mynah's.
_APP_ICON = Path(__file__).parent / "assets" / "mynah.ico"
# How long the "Transcript ready" note stays next to the icon.
_FLASH_SECONDS = 15


class _Target(AppKit.NSObject):
    """Objective-C target for menu items, the menu delegate and the timer."""

    def initWithOwner_(self, owner):
        self = objc.super(_Target, self).init()
        if self is None:
            return None
        self.owner = owner
        return self

    def menuNeedsUpdate_(self, menu):
        self.owner._rebuild_menu(menu)

    def menuAction_(self, sender):
        self.owner._on_action(str(sender.representedObject() or ""))

    def tick_(self, timer):
        self.owner._refresh_button()


class MenuBar:
    def __init__(self, backend, window) -> None:
        self._backend = backend
        self._window = window
        self._item = None
        self._target = None
        self._timer = None
        self._last_transcript: Optional[str] = None
        self._flash: Optional[tuple[str, float]] = None
        self._window_visible = True

    # ---- setup (main thread) ----

    def install_from_thread(self) -> None:
        """pywebview's start() callback: runs on a worker thread."""
        AppHelper.callAfter(self._install)

    def _install(self) -> None:
        try:
            bar = AppKit.NSStatusBar.systemStatusBar()
            self._item = bar.statusItemWithLength_(AppKit.NSVariableStatusItemLength)
            self._target = _Target.alloc().initWithOwner_(self)
            menu = AppKit.NSMenu.alloc().init()
            menu.setAutoenablesItems_(False)
            menu.setDelegate_(self._target)
            self._item.setMenu_(menu)
            self._item.button().setImagePosition_(AppKit.NSImageLeft)
            self._refresh_button()
            self._timer = Foundation.NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                1.0, self._target, "tick:", None, True,
            )
        except Exception:
            # Without the menu bar item the window must keep quitting on
            # close, or a closed window could never be got back.
            log.exception("Menu bar item could not be created")
            return
        self._backend.add_listener(self._on_backend_event)
        self._backend.hide_on_close = self._on_window_close
        log.info("Menu bar item installed")

    # ---- drawing ----

    def _refresh_button(self) -> None:
        if self._item is None:
            return
        state = self._backend.get_state()
        button = self._item.button()
        kind = status_icon(state)
        image = AppKit.NSImage.imageWithSystemSymbolName_accessibilityDescription_(
            _ICONS[kind], "Mynah",
        )
        if image is not None:
            image.setTemplate_(True)
            button.setImage_(image)
        title = status_title(state)
        color = AppKit.NSColor.systemRedColor() if title else None
        if not title and self._flash and self._flash[1] > time.time():
            title = self._flash[0]
        elif self._flash and self._flash[1] <= time.time():
            self._flash = None
        if title:
            attrs = {AppKit.NSFontAttributeName: AppKit.NSFont.monospacedDigitSystemFontOfSize_weight_(
                0, AppKit.NSFontWeightRegular)}
            if color is not None:
                attrs[AppKit.NSForegroundColorAttributeName] = color
            button.setAttributedTitle_(
                Foundation.NSAttributedString.alloc().initWithString_attributes_(" " + title, attrs)
            )
        else:
            button.setTitle_("")
        button.setToolTip_(f"Mynah — {state.get('status') or 'Ready'}")

    def _rebuild_menu(self, menu) -> None:
        menu.removeAllItems()
        model = build_menu(self._backend.get_state(), self._last_transcript)
        for entry in model:
            menu.addItem_(self._make_item(entry))

    def _make_item(self, entry: MenuItem):
        if entry.separator:
            return AppKit.NSMenuItem.separatorItem()
        item = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            entry.title, "menuAction:" if entry.action else None, "",
        )
        if entry.action:
            item.setTarget_(self._target)
            item.setRepresentedObject_(entry.action)
        if entry.children:
            sub = AppKit.NSMenu.alloc().initWithTitle_(entry.title)
            sub.setAutoenablesItems_(False)
            for child in entry.children:
                sub.addItem_(self._make_item(child))
            item.setSubmenu_(sub)
        item.setEnabled_(entry.enabled)
        return item

    # ---- window ----

    def _show_window(self) -> None:
        app = AppKit.NSApplication.sharedApplication()
        app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
        self._window.show()
        app.activateIgnoringOtherApps_(True)
        self._window_visible = True

    def _hide_window(self) -> None:
        self._window.hide()
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(
            AppKit.NSApplicationActivationPolicyAccessory,
        )
        self._window_visible = False

    def _on_window_close(self) -> None:
        """Window close button / Cmd-W, or Cmd-Q (pywebview routes app
        termination through the same closing event)."""
        event = AppKit.NSApplication.sharedApplication().currentEvent()
        is_cmd_q = (
            event is not None
            and event.type() == AppKit.NSEventTypeKeyDown
            and event.modifierFlags() & AppKit.NSEventModifierFlagCommand
            and (event.charactersIgnoringModifiers() or "").lower() == "q"
        )
        if is_cmd_q:
            AppHelper.callAfter(self._quit)
        else:
            self._hide_window()

    # ---- backend events (any thread) ----

    def _on_backend_event(self, event: str, payload: dict) -> None:
        if event == "transcribed":
            self._last_transcript = str(payload.get("path") or "") or None
            self._flash = ("Transcript ready", time.time() + _FLASH_SECONDS)
            AppHelper.callAfter(self._refresh_button)
        elif event in ("error", "confirm-close") and not self._window_visible:
            # Errors are shown in the window; bring it back so they're seen.
            AppHelper.callAfter(self._show_window)
        elif event == "state":
            AppHelper.callAfter(self._refresh_button)

    # ---- actions (main thread) ----

    def _in_background(self, fn: Callable[[], object]) -> None:
        def run() -> None:
            try:
                fn()
            except Exception:
                log.exception("Menu bar action failed")

        threading.Thread(target=run, daemon=True, name="menubar-action").start()

    def _known_recording(self, path: str) -> bool:
        return path in {r["path"] for r in self._backend.get_state().get("recordings") or []}

    def _on_action(self, action: str) -> None:
        kind, _, arg = action.partition(":")
        if kind == "open":
            self._show_window()
        elif kind == "settings":
            self._show_window()
            self._in_background(lambda: self._backend._emit_event("open-settings", {}))
        elif kind == "connect":
            self._in_background(self._connect)
        elif kind == "start":
            self._start_recording()
        elif kind == "stop":
            self._in_background(self._backend.stop_recording)
        elif kind == "transcribe" and self._known_recording(arg):
            self._in_background(lambda: self._transcribe(arg))
        elif kind == "transcript" and self._known_recording(arg):
            self._open_file(transcript_path_for(arg))
        elif kind == "transcript-file" and arg and arg == self._last_transcript:
            self._open_file(Path(arg))
        elif kind == "reveal" and self._known_recording(arg):
            AppKit.NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_(
                [Foundation.NSURL.fileURLWithPath_(arg)]
            )
        elif kind == "open-folder":
            self._in_background(self._backend.open_recordings_folder)
        elif kind == "quit":
            self._quit()
        else:
            log.warning("Ignoring unknown menu action %r", action)

    def _connect(self) -> None:
        res = self._backend.connect()
        if not res.get("ok") and res.get("error") == "not_configured":
            AppHelper.callAfter(self._on_action, "settings")

    def _transcribe(self, path: str) -> None:
        res = self._backend.transcribe_recording(path)
        if not res.get("ok"):
            AppHelper.callAfter(self._alert, "Can't transcribe", str(res.get("error") or ""))

    def _open_file(self, path: Path) -> None:
        if path.is_file():
            AppKit.NSWorkspace.sharedWorkspace().openURL_(Foundation.NSURL.fileURLWithPath_(str(path)))

    def _activate(self) -> None:
        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)

    def _new_alert(self):
        self._activate()
        alert = AppKit.NSAlert.alloc().init()
        icon = AppKit.NSImage.alloc().initWithContentsOfFile_(str(_APP_ICON))
        if icon is not None:
            alert.setIcon_(icon)
        return alert

    def _alert(self, title: str, message: str) -> None:
        alert = self._new_alert()
        alert.setMessageText_(title)
        alert.setInformativeText_(message)
        alert.runModal()

    def _start_recording(self) -> None:
        """Same consent gate as the window: the consent text must be
        shown and agreed to before the backend will record."""
        alert = self._new_alert()
        alert.setMessageText_("Start recording?")
        alert.setInformativeText_(CONSENT_DIALOG_TEXT)
        alert.addButtonWithTitle_("Start Recording")
        alert.addButtonWithTitle_("Cancel")
        field = AppKit.NSTextField.alloc().initWithFrame_(Foundation.NSMakeRect(0, 0, 300, 24))
        field.setPlaceholderString_("Meeting name (optional)")
        alert.setAccessoryView_(field)
        alert.window().setInitialFirstResponder_(field)
        granted = alert.runModal() == AppKit.NSAlertFirstButtonReturn
        name = str(field.stringValue() or "")
        self._in_background(lambda: self._backend.start_recording(name, granted))

    def _quit(self) -> None:
        if self._backend.has_active_session():
            alert = self._new_alert()
            alert.setMessageText_("Stop recording and quit?")
            alert.setInformativeText_("The recording so far will be saved.")
            alert.addButtonWithTitle_("Stop and Quit")
            alert.addButtonWithTitle_("Cancel")
            if alert.runModal() != AppKit.NSAlertFirstButtonReturn:
                return
        if self._timer is not None:
            self._timer.invalidate()
        self._in_background(self._backend.request_quit)
