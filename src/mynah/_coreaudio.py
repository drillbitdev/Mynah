"""macOS audio capture: a minimal PyAudio-compatible layer.

audio.AudioRecorder was written against PyAudioWPatch (Windows WASAPI).
This module provides the small slice of that API the recorder uses
(`PyAudio`, `paInt16` / `paFloat32`, and streams with `read()` /
`stop_stream()` / `close()`), so the recorder's mixing, channel-split and
timing logic stays shared across platforms. Two kinds of device:

- Real input devices (microphones, BlackHole…) through `sounddevice`,
  whose macOS wheels bundle PortAudio with the CoreAudio backend.
- A "Discord (app audio)" pseudo-device: a Core Audio process tap on
  Discord's processes (`_processtap`, macOS 14.2+). This is the default
  system-audio source — nothing to install, and only Discord's audio is
  recorded. A virtual loopback input such as BlackHole is the fallback
  on older macOS.

Streams feed a queue from an audio-thread callback rather than doing
blocking reads, so `stop_stream()` can always wake a reader thread that
is waiting for audio.
"""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Optional

import sounddevice as sd

from . import _processtap

log = logging.getLogger(__name__)

# Same numeric values as PyAudio's sample-format constants.
paFloat32 = 1
paInt16 = 8
_DTYPES = {paInt16: "int16", paFloat32: "float32"}

DISCORD_TAP_NAME = "Discord (app audio)"

# Virtual devices that carry another app's output back in as an input.
_VIRTUAL_INPUT_RE = re.compile(r"blackhole|soundflower|loopback", re.IGNORECASE)

# PortAudio only enumerates devices when it initialises, so a device
# plugged in (or BlackHole installed) after launch is invisible until it
# is re-initialised. That tears down any open PortAudio stream, so only
# refresh when none of ours is open.
_open_streams = 0
_open_streams_lock = threading.Lock()


def is_loopback_device(info: dict) -> bool:
    """True for a source of other apps' audio: the Discord tap or an
    input-capable virtual device such as BlackHole."""
    if info.get("processTap"):
        return True
    return (
        int(info.get("maxInputChannels") or 0) > 0
        and bool(_VIRTUAL_INPUT_RE.search(info.get("name") or ""))
    )


def _refresh_devices() -> None:
    with _open_streams_lock:
        if _open_streams:
            return
        try:
            sd._terminate()
            sd._initialize()
        except Exception as e:  # keep the stale list rather than fail
            log.debug("PortAudio re-initialise failed: %s", e)


def _to_pa_info(d: dict, index: int) -> dict:
    return {
        "index": index,
        "name": d.get("name") or "",
        "maxInputChannels": int(d.get("max_input_channels") or 0),
        "maxOutputChannels": int(d.get("max_output_channels") or 0),
        "defaultSampleRate": float(d.get("default_samplerate") or 48000),
    }


def _discord_tap_available() -> bool:
    try:
        return _processtap.is_supported() and bool(_processtap.find_processes())
    except Exception as e:
        log.debug("Discord tap unavailable: %s", e)
        return False


class PyAudio:
    def __init__(self) -> None:
        _refresh_devices()
        self._devices = [_to_pa_info(d, i) for i, d in enumerate(sd.query_devices())]
        if _discord_tap_available():
            self._devices.append({
                "index": len(self._devices),
                "name": DISCORD_TAP_NAME,
                "maxInputChannels": 2,
                "maxOutputChannels": 0,
                # Placeholder: the tap reports its real rate once created,
                # and streams expose it as `actual_rate`.
                "defaultSampleRate": 48000.0,
                "processTap": True,
            })

    def get_device_count(self) -> int:
        return len(self._devices)

    def get_device_info_by_index(self, index: int) -> dict:
        try:
            return self._devices[index]
        except IndexError as e:
            raise OSError(f"No audio device at index {index}") from e

    def get_default_input_device_info(self) -> dict:
        try:
            d = sd.query_devices(kind="input")
        except Exception as e:
            raise OSError(f"No default input device: {e}") from e
        return self.get_device_info_by_index(int(d["index"]))

    def get_default_wasapi_loopback(self) -> dict:
        """The default system-audio source: the Discord tap if available,
        else the first virtual loopback input (e.g. BlackHole). Named
        after the PyAudioWPatch method it stands in for."""
        candidates = [d for d in self._devices if is_loopback_device(d)]
        candidates.sort(key=lambda d: not d.get("processTap"))
        if candidates:
            return candidates[0]
        raise OSError("No Discord audio tap or virtual loopback input (e.g. BlackHole) found")

    def open(self, *, format: int, channels: int, rate: int, input: bool,
             input_device_index: int, frames_per_buffer: int):
        if not input:
            raise OSError("Only input streams are supported")
        if format not in _DTYPES:
            raise OSError(f"Unsupported sample format {format!r}")
        if self.get_device_info_by_index(input_device_index).get("processTap"):
            if format != paFloat32:
                raise OSError("The Discord audio tap only delivers float32")
            return _TapStream()
        return _InputStream(input_device_index, channels, rate, _DTYPES[format], frames_per_buffer)

    def terminate(self) -> None:
        pass  # sounddevice owns PortAudio's lifetime


class _QueuedStream:
    """Shared reader side: audio arrives on a queue from a callback."""

    _POLL_SECONDS = 0.25

    def __init__(self) -> None:
        self._queue: "queue.Queue[bytes]" = queue.Queue()
        self._stopped = threading.Event()

    def _push(self, data: bytes) -> None:
        self._queue.put(data)

    def _check_alive(self) -> None:
        """Raise OSError if the source has gone away. Called while idle."""

    def read(self, num_frames: int, exception_on_overflow: bool = False) -> bytes:
        """Return the next captured block (its size is set by the source,
        not `num_frames`). Returns b"" once stopped."""
        while True:
            try:
                data = self._queue.get(timeout=self._POLL_SECONDS)
            except queue.Empty:
                if self._stopped.is_set():
                    return b""
                self._check_alive()
                continue
            self._check_alive()
            return data


class _InputStream(_QueuedStream):
    """A real input device through sounddevice / PortAudio."""

    def __init__(self, device: int, channels: int, rate: int, dtype: str, blocksize: int) -> None:
        global _open_streams
        super().__init__()
        self.overflows = 0
        self._closed = True
        try:
            self._stream = sd.RawInputStream(
                device=device, channels=channels, samplerate=rate,
                dtype=dtype, blocksize=blocksize, callback=self._callback,
            )
            self._stream.start()
        except sd.PortAudioError as e:
            # AudioRecorder._open_native retries other formats on OSError.
            raise OSError(str(e)) from e
        with _open_streams_lock:
            _open_streams += 1
        self._closed = False

    def _callback(self, indata, frames, time_info, status) -> None:
        if status.input_overflow:
            self.overflows += 1
        self._push(bytes(indata))

    def _check_alive(self) -> None:
        if not self._stopped.is_set() and not self._stream.active:
            raise OSError("audio device stopped delivering data (unplugged?)")

    def stop_stream(self) -> None:
        self._stopped.set()
        try:
            self._stream.stop()
        except Exception:
            pass

    def close(self) -> None:
        global _open_streams
        if self._closed:
            return
        self._closed = True
        self._stopped.set()
        try:
            self._stream.close()
        finally:
            with _open_streams_lock:
                _open_streams -= 1
        if self.overflows:
            log.warning("Audio input overflowed %d time(s); some samples were dropped.", self.overflows)


def _permission_error() -> Optional[str]:
    """Why a tap would only record silence, or None if it should work."""
    status = _processtap.permission_status()
    if status == _processtap.PERMISSION_DENIED:
        return (
            "macOS is blocking Mynah from recording Discord's audio. Allow it in "
            "System Settings → Privacy & Security → Screen & System Audio "
            "Recording (under 'System Audio Recording Only'), then try again."
        )
    if status == _processtap.PERMISSION_NOT_ASKED and not _processtap.in_mac_app():
        return (
            "macOS only lets apps record Discord's audio after asking "
            "permission, and it can't ask when Mynah is started from a "
            "terminal — the recording would be silent. Start Mynah with "
            "Mynah.app (build it with macos/build_app.sh), or choose a "
            "BlackHole device or 'Mic only' in Settings."
        )
    return None


_PERMISSION_NAMES = {
    _processtap.PERMISSION_GRANTED: "granted",
    _processtap.PERMISSION_DENIED: "denied",
    _processtap.PERMISSION_NOT_ASKED: "not asked yet",
}


class _TapStream(_QueuedStream):
    """Discord's audio through a Core Audio process tap."""

    # How often to check that Discord is still running while recording.
    _LIVENESS_SECONDS = 2.0

    def __init__(self) -> None:
        super().__init__()
        problem = _permission_error()
        if problem:
            raise OSError(problem)
        processes = _processtap.find_processes()
        if not processes:
            raise OSError("Discord isn't running, so there is no Discord audio to record.")
        self._pids = [pid for _, pid in processes]
        self._heard_sound = False
        self._next_liveness = time.monotonic() + self._LIVENESS_SECONDS
        self._tap = _processtap.ProcessTap([obj for obj, _ in processes], self._push)
        self.actual_rate = int(round(self._tap.rate))
        self.actual_channels = self._tap.channels
        try:
            self._tap.start()
        except Exception:
            self._tap.close()
            raise
        log.info(
            "Tapping Discord's audio (%d processes, %d Hz, permission: %s)",
            len(processes), self.actual_rate, _PERMISSION_NAMES.get(_processtap.permission_status(), "unknown"),
        )

    def _push(self, data: bytes) -> None:
        if not self._heard_sound and any(data):  # any non-zero byte = sound
            self._heard_sound = True
        super()._push(data)

    def _check_alive(self) -> None:
        # A tap on processes that have exited keeps delivering silence
        # rather than failing, so check Discord itself.
        now = time.monotonic()
        if self._stopped.is_set() or now < self._next_liveness:
            return
        self._next_liveness = now + self._LIVENESS_SECONDS
        if not _processtap.pids_alive(self._pids):
            raise OSError("Discord quit during the recording")

    def stop_stream(self) -> None:
        self._stopped.set()
        try:
            self._tap.stop()
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._stopped.set()
        self._tap.close()
        if not self._heard_sound:
            # A blocked tap delivers digital silence instead of failing,
            # which looks just like a call where nobody else spoke.
            log.warning(
                "Discord's audio was completely silent for this whole "
                "recording. Expected if no one else spoke; otherwise check "
                "System Settings → Privacy & Security → Screen & System "
                "Audio Recording allows Mynah (permission: %s).",
                _PERMISSION_NAMES.get(_processtap.permission_status(), "unknown"),
            )
