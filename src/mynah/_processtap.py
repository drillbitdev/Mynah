"""Record another app's audio on macOS with a Core Audio process tap.

macOS 14.2+ can "tap" the audio output of specific processes: we ask Core
Audio for a tap on Discord's processes, wrap it in a private aggregate
device, and read the tap's audio from that device like an input. Nothing
needs installing and Discord's output routing is untouched; the first
use shows macOS's "System Audio Recording" permission prompt.

Everything here goes through ctypes (Core Audio's C API) plus PyObjC for
the one Objective-C class involved (CATapDescription); PyObjC is already
installed as pywebview's macOS backend.

Only Discord's own audio is captured — other apps' sound stays out of
the recording. That includes everyone in the call and Discord's own
sounds (join/leave chimes, pings), but never the local user's voice,
which Discord doesn't play back; that comes from the microphone.
"""
from __future__ import annotations

import ctypes
import logging
import os
import struct
import threading
from typing import Callable, Optional

log = logging.getLogger(__name__)

# Bundle IDs of Discord stable / Canary / PTB / Development and their
# helper processes (com.hnc.Discord.helper, ….helper.Renderer, …).
DISCORD_BUNDLE_PREFIX = "com.hnc.Discord"

_CA_PATH = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"


def _fourcc(code: str) -> int:
    return struct.unpack(">I", code.encode("ascii"))[0]


_SYSTEM_OBJECT = 1
_SCOPE_GLOBAL = _fourcc("glob")
_ELEMENT_MAIN = 0
_PROP_PROCESS_LIST = _fourcc("prs#")
_PROP_PROCESS_PID = _fourcc("ppid")
_PROP_PROCESS_BUNDLE_ID = _fourcc("pbid")
_PROP_TAP_FORMAT = _fourcc("tfmt")
_FORMAT_LINEAR_PCM = _fourcc("lpcm")
_FLAG_IS_FLOAT = 1 << 0
_FLAG_NON_INTERLEAVED = 1 << 5


class _Address(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32), ("scope", ctypes.c_uint32),
                ("element", ctypes.c_uint32)]


class _StreamDescription(ctypes.Structure):  # AudioStreamBasicDescription
    _fields_ = [("sample_rate", ctypes.c_double), ("format_id", ctypes.c_uint32),
                ("format_flags", ctypes.c_uint32), ("bytes_per_packet", ctypes.c_uint32),
                ("frames_per_packet", ctypes.c_uint32), ("bytes_per_frame", ctypes.c_uint32),
                ("channels_per_frame", ctypes.c_uint32), ("bits_per_channel", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32)]


class _AudioBuffer(ctypes.Structure):
    _fields_ = [("channels", ctypes.c_uint32), ("byte_size", ctypes.c_uint32),
                ("data", ctypes.c_void_p)]


class _AudioBufferList(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint32), ("buffers", _AudioBuffer * 1)]


_IOPROC = ctypes.CFUNCTYPE(
    ctypes.c_int32,                     # OSStatus
    ctypes.c_uint32,                    # AudioObjectID inDevice
    ctypes.c_void_p,                    # const AudioTimeStamp* inNow
    ctypes.POINTER(_AudioBufferList),   # const AudioBufferList* inInputData
    ctypes.c_void_p,                    # const AudioTimeStamp* inInputTime
    ctypes.c_void_p,                    # AudioBufferList* outOutputData
    ctypes.c_void_p,                    # const AudioTimeStamp* inOutputTime
    ctypes.c_void_p,                    # void* inClientData
)

_ca = None


def _coreaudio():
    global _ca
    if _ca is None:
        ca = ctypes.CDLL(_CA_PATH)
        ca.AudioObjectGetPropertyDataSize.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        ca.AudioObjectGetPropertyData.argtypes = [
            ctypes.c_uint32, ctypes.POINTER(_Address), ctypes.c_uint32,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        ca.AudioHardwareCreateProcessTap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        ca.AudioHardwareDestroyProcessTap.argtypes = [ctypes.c_uint32]
        ca.AudioHardwareCreateAggregateDevice.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        ca.AudioHardwareDestroyAggregateDevice.argtypes = [ctypes.c_uint32]
        ca.AudioDeviceCreateIOProcID.argtypes = [
            ctypes.c_uint32, _IOPROC, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        ca.AudioDeviceDestroyIOProcID.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        ca.AudioDeviceStart.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        ca.AudioDeviceStop.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        for fn in (ca.AudioObjectGetPropertyDataSize, ca.AudioObjectGetPropertyData,
                   ca.AudioHardwareCreateProcessTap, ca.AudioHardwareDestroyProcessTap,
                   ca.AudioHardwareCreateAggregateDevice, ca.AudioHardwareDestroyAggregateDevice,
                   ca.AudioDeviceCreateIOProcID, ca.AudioDeviceDestroyIOProcID,
                   ca.AudioDeviceStart, ca.AudioDeviceStop):
            fn.restype = ctypes.c_int32
        _ca = ca
    return _ca


def _check(status: int, what: str) -> None:
    if status != 0:
        code = struct.pack(">i", status)
        readable = code.decode("ascii") if all(32 <= b < 127 for b in code) else str(status)
        raise OSError(f"{what} failed (Core Audio error {readable!r})")


def _get_property(obj: int, selector: int) -> bytes:
    ca = _coreaudio()
    addr = _Address(selector, _SCOPE_GLOBAL, _ELEMENT_MAIN)
    size = ctypes.c_uint32()
    _check(ca.AudioObjectGetPropertyDataSize(obj, ctypes.byref(addr), 0, None, ctypes.byref(size)),
           "reading audio property size")
    buf = ctypes.create_string_buffer(size.value)
    _check(ca.AudioObjectGetPropertyData(obj, ctypes.byref(addr), 0, None, ctypes.byref(size), buf),
           "reading audio property")
    return buf.raw[: size.value]


def _cfstring_property(obj: int, selector: int) -> str:
    import objc

    raw = _get_property(obj, selector)
    ptr = struct.unpack("P", raw)[0]
    if not ptr:
        return ""
    # The getter returns a +1 CFStringRef; PyObjC takes ownership.
    return str(objc.objc_object(c_void_p=ctypes.c_void_p(ptr)))


def is_supported() -> bool:
    """Process taps exist on macOS 14.2+."""
    try:
        import objc

        _coreaudio()
        objc.lookUpClass("CATapDescription")
        return True
    except Exception:
        return False


def find_processes(bundle_prefix: str = DISCORD_BUNDLE_PREFIX) -> list[tuple[int, int]]:
    """(audio object ID, PID) for every audio-using process of the app.

    Core Audio only lists processes that have set up audio; Discord's
    helpers do so at launch, so they show up whenever Discord is running.
    """
    raw = _get_property(_SYSTEM_OBJECT, _PROP_PROCESS_LIST)
    found = []
    for obj in struct.unpack(f"{len(raw) // 4}I", raw):
        try:
            if _cfstring_property(obj, _PROP_PROCESS_BUNDLE_ID).startswith(bundle_prefix):
                found.append((obj, struct.unpack("i", _get_property(obj, _PROP_PROCESS_PID))[0]))
        except OSError:
            continue  # process went away mid-scan
    return found


class ProcessTap:
    """A running tap on some processes' mixed-down stereo output.

    `on_audio` is called from Core Audio's I/O thread with interleaved
    float32 stereo bytes; keep it short (e.g. put on a queue).
    """

    def __init__(self, process_object_ids: list[int], on_audio: Callable[[bytes], None]) -> None:
        if not process_object_ids:
            raise OSError("No processes to tap")
        self._on_audio = on_audio
        self._tap_id = ctypes.c_uint32(0)
        self._device_id = ctypes.c_uint32(0)
        self._ioproc_id = ctypes.c_void_p()
        self._ioproc = _IOPROC(self._io_callback)  # keep a reference: CoreAudio holds the pointer
        self._started = False
        self.rate = 0.0
        self.channels = 0
        try:
            self._create(process_object_ids)
        except Exception:
            self.close()
            raise

    def _create(self, process_object_ids: list[int]) -> None:
        import objc
        from Foundation import NSUUID

        ca = _coreaudio()
        CATapDescription = objc.lookUpClass("CATapDescription")
        desc = CATapDescription.alloc().initStereoMixdownOfProcesses_(list(process_object_ids))
        tap_uuid = NSUUID.UUID()
        desc.setUUID_(tap_uuid)
        desc.setName_("Mynah Discord tap")
        desc.setPrivate_(True)
        desc.setMuteBehavior_(0)  # CATapUnmuted: the user still hears the call
        _check(ca.AudioHardwareCreateProcessTap(objc.pyobjc_id(desc), ctypes.byref(self._tap_id)),
               "creating the audio tap")

        fmt = _StreamDescription.from_buffer_copy(_get_property(self._tap_id.value, _PROP_TAP_FORMAT))
        if (fmt.format_id != _FORMAT_LINEAR_PCM or not fmt.format_flags & _FLAG_IS_FLOAT
                or fmt.bits_per_channel != 32 or fmt.format_flags & _FLAG_NON_INTERLEAVED):
            raise OSError(f"Unexpected tap format (id {fmt.format_id:#x}, flags {fmt.format_flags:#x})")
        self.rate = fmt.sample_rate
        self.channels = fmt.channels_per_frame

        aggregate = {
            "name": "Mynah Discord tap",
            "uid": NSUUID.UUID().UUIDString(),
            "private": True,       # invisible to other apps
            "stacked": False,
            "tapautostart": True,
            "taps": [{"uid": tap_uuid.UUIDString(), "drift": True}],
        }
        from Foundation import NSDictionary

        _check(ca.AudioHardwareCreateAggregateDevice(
            objc.pyobjc_id(NSDictionary.dictionaryWithDictionary_(aggregate)),
            ctypes.byref(self._device_id)), "creating the tap's capture device")
        _check(ca.AudioDeviceCreateIOProcID(self._device_id.value, self._ioproc, None,
                                            ctypes.byref(self._ioproc_id)),
               "registering the tap callback")

    def _io_callback(self, device, now, input_list, input_time, output_list, output_time, client):
        try:
            abl = input_list.contents
            n = abl.count
            if n:
                buffers = ctypes.cast(ctypes.byref(abl.buffers), ctypes.POINTER(_AudioBuffer))
                b = buffers[0]
                if b.data and b.byte_size:
                    self._on_audio(ctypes.string_at(b.data, b.byte_size))
        except Exception:  # never let an exception unwind into Core Audio
            log.exception("process tap callback failed")
        return 0

    def start(self) -> None:
        _check(_coreaudio().AudioDeviceStart(self._device_id.value, self._ioproc_id),
               "starting the audio tap")
        self._started = True

    def stop(self) -> None:
        if self._started:
            self._started = False
            _coreaudio().AudioDeviceStop(self._device_id.value, self._ioproc_id)

    def close(self) -> None:
        ca = _coreaudio()
        self.stop()
        if self._ioproc_id.value:
            ca.AudioDeviceDestroyIOProcID(self._device_id.value, self._ioproc_id)
            self._ioproc_id = ctypes.c_void_p()
        if self._device_id.value:
            ca.AudioHardwareDestroyAggregateDevice(self._device_id.value)
            self._device_id = ctypes.c_uint32(0)
        if self._tap_id.value:
            ca.AudioHardwareDestroyProcessTap(self._tap_id.value)
            self._tap_id = ctypes.c_uint32(0)


PERMISSION_GRANTED = 0
PERMISSION_DENIED = 1
PERMISSION_NOT_ASKED = 2


def permission_status() -> Optional[int]:
    """macOS "System Audio Recording" permission for this app.

    Uses TCC's preflight call (private API, so treat None — unavailable —
    as "unknown" and carry on). Without the permission a tap does not
    fail: it delivers silence, which is why this check exists.
    """
    try:
        tcc = ctypes.CDLL("/System/Library/PrivateFrameworks/TCC.framework/TCC")
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        tcc.TCCAccessPreflight.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        tcc.TCCAccessPreflight.restype = ctypes.c_int
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        service = cf.CFStringCreateWithCString(None, b"kTCCServiceAudioCapture", 0x08000100)
        try:
            return tcc.TCCAccessPreflight(service, None)
        finally:
            cf.CFRelease(service)
    except Exception:
        return None


def request_permission() -> None:
    """Show the permission prompt now (if not yet answered) by briefly
    creating a system-wide tap, so it doesn't interrupt the start of the
    first recording. Only prompts inside an app bundle that declares
    NSAudioCaptureUsageDescription (see macos/build_app.sh)."""
    import objc

    ca = _coreaudio()
    desc = objc.lookUpClass("CATapDescription").alloc().initStereoGlobalTapButExcludeProcesses_([])
    desc.setPrivate_(True)
    tap = ctypes.c_uint32(0)
    if ca.AudioHardwareCreateProcessTap(objc.pyobjc_id(desc), ctypes.byref(tap)) == 0:
        ca.AudioHardwareDestroyProcessTap(tap.value)


def in_mac_app() -> bool:
    """True when launched through the Mynah.app launcher, which declares
    the microphone and system-audio permissions macOS requires."""
    return os.environ.get("MYNAH_MAC_APP") == "1"


def pids_alive(pids: list[int]) -> bool:
    """True if any of `pids` is still running."""
    for pid in pids:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            continue
        except PermissionError:
            return True
    return False
