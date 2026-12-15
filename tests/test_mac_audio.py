"""Tests for macOS audio capture (`_coreaudio`) and its wiring into
audio.py. A fake `sounddevice` stands in so these run on any OS."""
from __future__ import annotations

import importlib
import sys
import threading
import time
import types

import pytest


class _Status:
    def __init__(self, overflow: bool = False) -> None:
        self.input_overflow = overflow


class FakeRawInputStream:
    instances: list = []

    def __init__(self, *, device, channels, samplerate, dtype, blocksize, callback):
        if device == 1:  # the speakers: no input channels
            raise FakePortAudioError("Invalid device")
        self.kwargs = dict(device=device, channels=channels, samplerate=samplerate,
                           dtype=dtype, blocksize=blocksize)
        self.callback = callback
        self.active = False
        self.closed = False
        FakeRawInputStream.instances.append(self)

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True
        self.active = False

    def feed(self, data: bytes, overflow: bool = False):
        self.callback(data, len(data), None, _Status(overflow))


class FakePortAudioError(Exception):
    pass


DEVICES = [
    {"name": "MacBook Pro Microphone", "max_input_channels": 1,
     "max_output_channels": 0, "default_samplerate": 48000.0},
    {"name": "MacBook Pro Speakers", "max_input_channels": 0,
     "max_output_channels": 2, "default_samplerate": 44100.0},
    {"name": "BlackHole 2ch", "max_input_channels": 2,
     "max_output_channels": 2, "default_samplerate": 48000.0},
]


@pytest.fixture
def coreaudio(monkeypatch: pytest.MonkeyPatch):
    sd = types.ModuleType("sounddevice")
    sd.devices = list(DEVICES)
    sd.reinits = 0
    sd.query_devices = lambda kind=None: (
        {**sd.devices[0], "index": 0} if kind == "input" else sd.devices
    )
    sd.RawInputStream = FakeRawInputStream
    sd.PortAudioError = FakePortAudioError

    def _terminate():
        sd.reinits += 1
    sd._terminate = _terminate
    sd._initialize = lambda: None
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    FakeRawInputStream.instances = []
    sys.modules.pop("mynah._coreaudio", None)
    mod = importlib.import_module("mynah._coreaudio")
    mod._QueuedStream._POLL_SECONDS = 0.02
    # No Discord tap unless a test opts in (see `discord_tap`).
    monkeypatch.setattr(mod, "_discord_tap_available", lambda: False)
    yield mod
    sys.modules.pop("mynah._coreaudio", None)


class TestDevices:
    def test_info_uses_pyaudio_keys(self, coreaudio) -> None:
        pa = coreaudio.PyAudio()
        assert pa.get_device_count() == 3
        assert pa.get_device_info_by_index(2) == {
            "index": 2, "name": "BlackHole 2ch", "maxInputChannels": 2,
            "maxOutputChannels": 2, "defaultSampleRate": 48000.0,
        }

    def test_bad_index_is_oserror(self, coreaudio) -> None:
        with pytest.raises(OSError):
            coreaudio.PyAudio().get_device_info_by_index(7)

    def test_default_input(self, coreaudio) -> None:
        assert coreaudio.PyAudio().get_default_input_device_info()["name"] == "MacBook Pro Microphone"

    def test_default_loopback_is_first_virtual_input(self, coreaudio) -> None:
        assert coreaudio.PyAudio().get_default_wasapi_loopback()["name"] == "BlackHole 2ch"

    def test_no_virtual_input_is_oserror(self, coreaudio) -> None:
        sys.modules["sounddevice"].devices = DEVICES[:2]
        with pytest.raises(OSError, match="BlackHole"):
            coreaudio.PyAudio().get_default_wasapi_loopback()

    @pytest.mark.parametrize("name,ins,expected", [
        ("BlackHole 2ch", 2, True),
        ("BlackHole 16ch", 16, True),
        ("Loopback Audio", 2, True),
        ("Soundflower (2ch)", 2, True),
        ("BlackHole 2ch", 0, False),   # output side only
        ("MacBook Pro Microphone", 1, False),
    ])
    def test_is_loopback_device(self, coreaudio, name, ins, expected) -> None:
        assert coreaudio.is_loopback_device({"name": name, "maxInputChannels": ins}) is expected

    def test_refresh_skipped_while_stream_open(self, coreaudio) -> None:
        sd = sys.modules["sounddevice"]
        coreaudio.PyAudio()
        assert sd.reinits == 1
        stream = coreaudio.PyAudio().open(
            format=coreaudio.paInt16, channels=1, rate=48000, input=True,
            input_device_index=0, frames_per_buffer=1024,
        )
        coreaudio.PyAudio()  # must not tear down the open stream
        assert sd.reinits == 2
        stream.close()
        coreaudio.PyAudio()
        assert sd.reinits == 3


class TestInputStream:
    def _open(self, coreaudio, fmt=None, device=0):
        return coreaudio.PyAudio().open(
            format=fmt or coreaudio.paInt16, channels=2, rate=48000, input=True,
            input_device_index=device, frames_per_buffer=1024,
        )

    def test_opens_with_requested_parameters(self, coreaudio) -> None:
        self._open(coreaudio, fmt=coreaudio.paFloat32)
        assert FakeRawInputStream.instances[-1].kwargs == dict(
            device=0, channels=2, samplerate=48000, dtype="float32", blocksize=1024,
        )

    def test_portaudio_error_becomes_oserror(self, coreaudio) -> None:
        with pytest.raises(OSError, match="Invalid device"):
            self._open(coreaudio, device=1)
        assert coreaudio._open_streams == 0

    def test_unsupported_format_rejected(self, coreaudio) -> None:
        with pytest.raises(OSError):
            self._open(coreaudio, fmt=1234)

    def test_read_returns_blocks_in_order(self, coreaudio) -> None:
        s = self._open(coreaudio)
        fake = FakeRawInputStream.instances[-1]
        fake.feed(b"ab")
        fake.feed(b"cd")
        assert s.read(1024) == b"ab"
        assert s.read(1024) == b"cd"

    def test_stop_wakes_a_blocked_reader(self, coreaudio) -> None:
        s = self._open(coreaudio)
        got: list = []
        t = threading.Thread(target=lambda: got.append(s.read(1024)))
        t.start()
        time.sleep(0.05)
        s.stop_stream()
        t.join(timeout=1)
        assert got == [b""]

    def test_device_vanishing_raises(self, coreaudio) -> None:
        s = self._open(coreaudio)
        FakeRawInputStream.instances[-1].active = False  # e.g. unplugged
        with pytest.raises(OSError, match="stopped delivering"):
            s.read(1024)

    def test_close_is_idempotent_and_counts(self, coreaudio) -> None:
        s = self._open(coreaudio)
        assert coreaudio._open_streams == 1
        s.close()
        s.close()
        assert coreaudio._open_streams == 0
        assert FakeRawInputStream.instances[-1].closed

    def test_overflows_counted(self, coreaudio) -> None:
        s = self._open(coreaudio)
        FakeRawInputStream.instances[-1].feed(b"x", overflow=True)
        assert s.overflows == 1


class TestAudioWiring:
    @pytest.fixture
    def mac_audio(self, coreaudio, monkeypatch: pytest.MonkeyPatch):
        from mynah import audio

        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(audio, "pyaudio", coreaudio)
        monkeypatch.setattr(audio, "DEFAULT_DEVICE_TAG", " (default)")
        return audio

    def test_lists_blackhole_as_default(self, mac_audio) -> None:
        assert [d["label"] for d in mac_audio.list_loopback_devices()] == ["BlackHole 2ch (default)"]

    def test_configured_label_resolves(self, mac_audio) -> None:
        r = mac_audio.AudioRecorder(loopback_device_name="BlackHole 2ch (default)")
        r._pa = mac_audio.pyaudio.PyAudio()
        assert r._resolve_loopback_device()["name"] == "BlackHole 2ch"

    def test_missing_blackhole_gives_setup_help(self, mac_audio) -> None:
        sys.modules["sounddevice"].devices = DEVICES[:2]
        r = mac_audio.AudioRecorder()
        r._pa = mac_audio.pyaudio.PyAudio()
        with pytest.raises(RuntimeError, match="brew install --cask blackhole-2ch"):
            r._resolve_loopback_device()

    def test_no_backend_message_names_sounddevice(self, mac_audio, monkeypatch) -> None:
        monkeypatch.setattr(mac_audio, "pyaudio", None)
        with pytest.raises(RuntimeError, match="sounddevice"):
            mac_audio.AudioRecorder().start()

    def test_mixed_recording_end_to_end(self, mac_audio, tmp_path) -> None:
        import wave

        import numpy as np

        r = mac_audio.AudioRecorder(source=mac_audio.SOURCE_MIXED)
        r.start()
        mic, sys_ = FakeRawInputStream.instances[-2:]
        # 0.1 s of a constant tone on each: mic int16 mono, BlackHole float32 stereo.
        mic.feed(np.full(4800, 1000, dtype=np.int16).tobytes())
        sys_.feed(np.full((4800, 2), 0.25, dtype=np.float32).tobytes())
        time.sleep(0.1)
        out = r.stop(tmp_path / "x.wav")
        with wave.open(str(out)) as w:
            assert (w.getframerate(), w.getnchannels()) == (48000, 2)
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
        assert a[:, 0].max() > 0 and a[:, 1].max() > 0  # L = mic, R = BlackHole
        assert mac_audio.pyaudio._open_streams == 0


# ------------------------------------------------------------ Discord tap


class FakeProcessTap:
    instances: list = []

    def __init__(self, object_ids, on_audio):
        self.object_ids = list(object_ids)
        self.on_audio = on_audio
        self.rate = 44100.0   # differs from the pseudo-device's placeholder
        self.channels = 2
        self.started = False
        self.closed = False
        FakeProcessTap.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


@pytest.fixture
def discord_tap(coreaudio, monkeypatch: pytest.MonkeyPatch):
    """Discord running with two audio processes, permission granted."""
    pt = coreaudio._processtap
    state = types.SimpleNamespace(
        processes=[(132, 7057), (133, 7065)], permission=pt.PERMISSION_GRANTED,
        in_app=True, alive=True,
    )
    FakeProcessTap.instances = []
    monkeypatch.setattr(coreaudio, "_discord_tap_available", lambda: bool(state.processes))
    monkeypatch.setattr(pt, "find_processes", lambda: list(state.processes))
    monkeypatch.setattr(pt, "permission_status", lambda: state.permission)
    monkeypatch.setattr(pt, "in_mac_app", lambda: state.in_app)
    monkeypatch.setattr(pt, "pids_alive", lambda pids: state.alive)
    monkeypatch.setattr(pt, "ProcessTap", FakeProcessTap)
    return state


def _open_tap(coreaudio, fmt=None):
    pa = coreaudio.PyAudio()
    tap = next(d for d in pa._devices if d.get("processTap"))
    return pa.open(format=fmt or coreaudio.paFloat32, channels=2, rate=48000, input=True,
                   input_device_index=tap["index"], frames_per_buffer=1024)


class TestDiscordTapDevice:
    def test_listed_and_preferred_over_blackhole(self, coreaudio, discord_tap) -> None:
        pa = coreaudio.PyAudio()
        assert pa.get_device_count() == 4
        assert pa.get_default_wasapi_loopback()["name"] == coreaudio.DISCORD_TAP_NAME

    def test_absent_when_discord_not_running(self, coreaudio, discord_tap) -> None:
        discord_tap.processes = []
        pa = coreaudio.PyAudio()
        assert pa.get_device_count() == 3
        assert pa.get_default_wasapi_loopback()["name"] == "BlackHole 2ch"

    def test_taps_every_discord_process_and_reports_real_rate(self, coreaudio, discord_tap) -> None:
        s = _open_tap(coreaudio)
        tap = FakeProcessTap.instances[-1]
        assert tap.object_ids == [132, 133] and tap.started
        assert (s.actual_rate, s.actual_channels) == (44100, 2)

    def test_only_float32(self, coreaudio, discord_tap) -> None:
        with pytest.raises(OSError, match="float32"):
            _open_tap(coreaudio, fmt=coreaudio.paInt16)

    def test_reads_tapped_audio_and_stops(self, coreaudio, discord_tap) -> None:
        s = _open_tap(coreaudio)
        FakeProcessTap.instances[-1].on_audio(b"abcd")
        assert s.read(1024) == b"abcd"
        s.stop_stream()
        assert s.read(1024) == b""
        s.close()
        assert FakeProcessTap.instances[-1].closed

    def test_discord_quitting_mid_recording_raises(self, coreaudio, discord_tap) -> None:
        s = _open_tap(coreaudio)
        s._LIVENESS_SECONDS = 0
        s._next_liveness = 0
        discord_tap.alive = False
        with pytest.raises(OSError, match="Discord quit"):
            s.read(1024)

    def test_denied_permission_explains_where_to_allow(self, coreaudio, discord_tap) -> None:
        discord_tap.permission = coreaudio._processtap.PERMISSION_DENIED
        with pytest.raises(OSError, match="Privacy & Security"):
            _open_tap(coreaudio)
        assert FakeProcessTap.instances == []

    def test_unasked_outside_app_points_to_launcher(self, coreaudio, discord_tap) -> None:
        discord_tap.permission = coreaudio._processtap.PERMISSION_NOT_ASKED
        discord_tap.in_app = False
        with pytest.raises(OSError, match="Mynah.app"):
            _open_tap(coreaudio)

    def test_unasked_inside_app_proceeds_to_prompt(self, coreaudio, discord_tap) -> None:
        discord_tap.permission = coreaudio._processtap.PERMISSION_NOT_ASKED
        _open_tap(coreaudio)
        assert FakeProcessTap.instances[-1].started

    def test_permission_check_unavailable_proceeds(self, coreaudio, discord_tap) -> None:
        discord_tap.permission = None
        _open_tap(coreaudio)
        assert FakeProcessTap.instances[-1].started


class TestRecordingWithDiscordTap:
    def test_mixed_recording_uses_tap_rate(self, coreaudio, discord_tap, monkeypatch, tmp_path) -> None:
        import wave

        import numpy as np

        from mynah import audio

        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(audio, "pyaudio", coreaudio)
        r = audio.AudioRecorder(source=audio.SOURCE_MIXED)
        r.start()
        assert r._sys_spec.rate == 44100  # the tap's real rate, not 48000
        mic = FakeRawInputStream.instances[-1]
        tap = FakeProcessTap.instances[-1]
        # 0.5 s each: mic 48 kHz int16 mono, Discord 44.1 kHz float32 stereo.
        mic.feed(np.full(24000, 1000, dtype=np.int16).tobytes())
        tap.on_audio(np.full((22050, 2), 0.25, dtype=np.float32).tobytes())
        time.sleep(0.1)
        out = r.stop(tmp_path / "x.wav")
        with wave.open(str(out)) as w:
            seconds = w.getnframes() / w.getframerate()
            a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2)
        assert abs(seconds - 0.5) < 0.01   # would be ~0.46 s if 48 kHz were assumed
        assert a[:, 0].max() > 0 and a[:, 1].max() > 0
        assert tap.closed


class TestProcessTapHelpers:
    def test_pids_alive(self) -> None:
        import os

        from mynah import _processtap

        assert _processtap.pids_alive([os.getpid()])
        assert not _processtap.pids_alive([2 ** 22 + 12345])

    def test_in_mac_app_reads_launcher_env(self, monkeypatch) -> None:
        from mynah import _processtap

        monkeypatch.setenv("MYNAH_MAC_APP", "1")
        assert _processtap.in_mac_app()
        monkeypatch.delenv("MYNAH_MAC_APP")
        assert not _processtap.in_mac_app()

    def test_fourcc(self) -> None:
        from mynah import _processtap

        assert _processtap._fourcc("glob") == 0x676C6F62


class TestSilenceWarning:
    def test_all_silent_tap_warns_with_permission(self, coreaudio, discord_tap, caplog) -> None:
        s = _open_tap(coreaudio)
        FakeProcessTap.instances[-1].on_audio(bytes(64))
        with caplog.at_level("WARNING"):
            s.close()
            s.close()  # idempotent: warns once
        assert [r.message for r in caplog.records].count(next(
            r.message for r in caplog.records if "completely silent" in r.message)) == 1
        assert "permission: granted" in caplog.text

    def test_sound_suppresses_warning(self, coreaudio, discord_tap, caplog) -> None:
        s = _open_tap(coreaudio)
        FakeProcessTap.instances[-1].on_audio(bytes(8) + b"\x01")
        with caplog.at_level("WARNING"):
            s.close()
        assert "completely silent" not in caplog.text


class TestStartAlignment:
    """A late-starting side is padded at the head so both channels share
    time zero (the earlier stream's first sample)."""

    def _recorder(self, mic_start, sys_start):
        import numpy as np

        from mynah import audio

        r = audio.AudioRecorder(source=audio.SOURCE_MIXED)
        r._stream_start = {"mic": mic_start, "sys": sys_start}
        mic = np.arange(1, 48001, dtype=np.int16)   # 1 s
        sys_ = np.arange(1, 48001, dtype=np.int16)
        return r, mic, sys_

    def test_late_system_audio_padded(self) -> None:
        r, mic, sys_ = self._recorder(100.0, 101.25)
        m, s = r._align_starts(mic, sys_)
        assert len(m) == 48000 and len(s) == 48000 + 60000
        assert not s[:60000].any() and s[60000] == 1

    def test_late_mic_padded(self) -> None:
        r, mic, sys_ = self._recorder(100.5, 100.0)
        m, s = r._align_starts(mic, sys_)
        assert len(m) == 48000 + 24000 and len(s) == 48000
        assert not m[:24000].any()

    def test_small_offsets_left_alone(self) -> None:
        r, mic, sys_ = self._recorder(100.0, 100.05)
        m, s = r._align_starts(mic, sys_)
        assert len(m) == len(s) == 48000

    def test_missing_start_time_left_alone(self) -> None:
        r, mic, sys_ = self._recorder(100.0, None)
        r._stream_start.pop("sys")
        m, s = r._align_starts(mic, sys_)
        assert len(m) == len(s) == 48000

    def test_capture_records_first_sample_time_net_of_block(self, monkeypatch) -> None:
        from mynah import audio

        r = audio.AudioRecorder(source=audio.SOURCE_MIXED)
        r._mic_spec = audio._StreamSpec(rate=48000, channels=1, pa_format=8, np_dtype=__import__("numpy").int16)
        r._running = True
        blocks = [b"", bytes(4800 * 2)]  # an empty read, then 0.1 s of audio

        class Stream:
            def read(self, n, exception_on_overflow=False):
                if not blocks:
                    r._running = False
                    return b""
                return blocks.pop(0)

        monkeypatch.setattr(audio.time, "time", lambda: 1000.0)
        sink: list = []
        r._capture(Stream(), sink, "mic")
        assert sink == [bytes(4800 * 2)]          # empty reads not stored
        assert abs(r._stream_start["mic"] - 999.9) < 1e-9
