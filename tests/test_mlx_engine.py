"""Tests for the MLX (Apple GPU) Whisper engine and engine selection.

None of these need mlx: mlx_whisper, huggingface_hub, whisperx and
torch are replaced by fakes, so they run on Ubuntu CI.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from mynah import _mlxwhisper, transcription
from mynah._mlxwhisper import mlx_available as real_mlx_available
from mynah.transcription import (
    ENGINE_AUTO,
    ENGINE_FASTER_WHISPER,
    ENGINE_MLX,
    _choose_engine,
    transcription_kwargs,
)


@pytest.fixture
def with_mlx(monkeypatch):
    monkeypatch.setattr(_mlxwhisper, "mlx_available", lambda: True)


def _ct2_dir(tmp_path: Path) -> Path:
    d = tmp_path / "ct2"
    d.mkdir()
    (d / "model.bin").write_bytes(b"x")
    return d


def _mlx_dir(tmp_path: Path, weights: str = "weights.safetensors") -> Path:
    d = tmp_path / "mlx"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / weights).write_bytes(b"x")
    return d


class TestMlxAvailable:
    def test_false_off_mac(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        assert real_mlx_available() is False

    def test_false_on_intel_mac(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(_mlxwhisper.platform, "machine", lambda: "x86_64")
        assert real_mlx_available() is False

    def test_needs_package_on_apple_silicon(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")
        monkeypatch.setattr(_mlxwhisper.platform, "machine", lambda: "arm64")
        monkeypatch.setattr(
            _mlxwhisper.importlib.util, "find_spec",
            lambda name: object() if name == "mlx_whisper" else None,
        )
        assert real_mlx_available() is True
        monkeypatch.setattr(_mlxwhisper.importlib.util, "find_spec", lambda name: None)
        assert real_mlx_available() is False


class TestMlxRepoFor:
    @pytest.mark.parametrize("name,repo", [
        ("large-v3-turbo", "mlx-community/whisper-large-v3-turbo"),
        ("large", "mlx-community/whisper-large-v3-mlx"),
        ("small.en", "mlx-community/whisper-small.en-mlx"),
        ("distil-large-v3", "mlx-community/distil-whisper-large-v3"),
        ("mlx-community/whisper-large-v3-turbo-8bit", "mlx-community/whisper-large-v3-turbo-8bit"),
    ])
    def test_known(self, name, repo) -> None:
        assert _mlxwhisper.mlx_repo_for(name) == repo

    @pytest.mark.parametrize("name", ["distil-small.en", "distil-large-v2", "someone/ct2-finetune"])
    def test_unknown(self, name) -> None:
        assert _mlxwhisper.mlx_repo_for(name) is None

    def test_every_known_settings_name_is_valid(self) -> None:
        # The mapping must not invent names the validator would refuse.
        assert set(_mlxwhisper.MLX_MODEL_REPOS) <= transcription._KNOWN_WHISPER_MODELS


class TestIsMlxModelDir:
    def test_safetensors(self, tmp_path) -> None:
        assert _mlxwhisper.is_mlx_model_dir(_mlx_dir(tmp_path))

    def test_npz(self, tmp_path) -> None:
        assert _mlxwhisper.is_mlx_model_dir(_mlx_dir(tmp_path, "weights.npz"))

    def test_ct2_is_not_mlx(self, tmp_path) -> None:
        assert not _mlxwhisper.is_mlx_model_dir(_ct2_dir(tmp_path))


class TestChooseEngine:
    def test_auto_without_mlx_is_faster_whisper(self) -> None:
        assert _choose_engine(ENGINE_AUTO, "large-v3-turbo", None) == (
            ENGINE_FASTER_WHISPER, "large-v3-turbo",
        )

    def test_auto_with_mlx_maps_name(self, with_mlx) -> None:
        assert _choose_engine(ENGINE_AUTO, "large-v3-turbo", None) == (
            ENGINE_MLX, "mlx-community/whisper-large-v3-turbo",
        )

    def test_auto_with_mlx_falls_back_for_unconverted_model(self, with_mlx) -> None:
        assert _choose_engine(ENGINE_AUTO, "distil-small.en", None) == (
            ENGINE_FASTER_WHISPER, "distil-small.en",
        )

    def test_auto_with_mlx_keeps_custom_ct2_repo_on_faster_whisper(self, with_mlx) -> None:
        assert _choose_engine(ENGINE_AUTO, "someone/ct2-finetune", None) == (
            ENGINE_FASTER_WHISPER, "someone/ct2-finetune",
        )

    def test_forced_faster_whisper_on_mac(self, with_mlx) -> None:
        assert _choose_engine(ENGINE_FASTER_WHISPER, "large-v3-turbo", None) == (
            ENGINE_FASTER_WHISPER, "large-v3-turbo",
        )

    def test_forced_mlx_without_mlx_explains(self) -> None:
        with pytest.raises(RuntimeError, match="Apple Silicon"):
            _choose_engine(ENGINE_MLX, "large-v3-turbo", None)

    def test_forced_mlx_unconverted_model_explains(self, with_mlx) -> None:
        with pytest.raises(RuntimeError, match="no MLX version"):
            _choose_engine(ENGINE_MLX, "distil-small.en", None)

    def test_forced_mlx_trusts_custom_repo(self, with_mlx) -> None:
        assert _choose_engine(ENGINE_MLX, "me/my-mlx-whisper", None) == (
            ENGINE_MLX, "me/my-mlx-whisper",
        )

    def test_unknown_engine_rejected(self) -> None:
        with pytest.raises(RuntimeError, match="Unknown transcription engine"):
            _choose_engine("gpu", "large-v3-turbo", None)

    def test_bad_model_name_still_rejected(self, with_mlx) -> None:
        with pytest.raises(RuntimeError, match="Unsupported"):
            _choose_engine(ENGINE_AUTO, "../../etc", None)

    # -- local folders: their format picks the engine --

    def test_ct2_folder_uses_faster_whisper_even_with_mlx(self, tmp_path, with_mlx) -> None:
        d = _ct2_dir(tmp_path)
        assert _choose_engine(ENGINE_AUTO, "large-v3-turbo", str(d)) == (
            ENGINE_FASTER_WHISPER, str(d),
        )

    def test_ct2_folder_with_forced_mlx_explains(self, tmp_path, with_mlx) -> None:
        with pytest.raises(RuntimeError, match="CTranslate2"):
            _choose_engine(ENGINE_MLX, "large-v3-turbo", str(_ct2_dir(tmp_path)))

    def test_mlx_folder_uses_mlx(self, tmp_path, with_mlx) -> None:
        d = _mlx_dir(tmp_path)
        assert _choose_engine(ENGINE_AUTO, "large-v3-turbo", str(d)) == (ENGINE_MLX, str(d))

    def test_mlx_folder_without_mlx_explains(self, tmp_path) -> None:
        with pytest.raises(RuntimeError, match="only runs on an Apple Silicon"):
            _choose_engine(ENGINE_AUTO, "large-v3-turbo", str(_mlx_dir(tmp_path)))

    def test_mlx_folder_with_forced_faster_whisper_explains(self, tmp_path, with_mlx) -> None:
        with pytest.raises(RuntimeError, match="faster-whisper can't load"):
            _choose_engine(ENGINE_FASTER_WHISPER, "large-v3-turbo", str(_mlx_dir(tmp_path)))

    def test_folder_of_neither_kind_explains(self, tmp_path) -> None:
        with pytest.raises(RuntimeError, match="neither"):
            _choose_engine(ENGINE_AUTO, "large-v3-turbo", str(tmp_path))

    def test_relative_folder_rejected(self) -> None:
        with pytest.raises(RuntimeError, match="absolute"):
            _choose_engine(ENGINE_AUTO, "large-v3-turbo", "models/whisper")

    def test_missing_folder_rejected(self, tmp_path) -> None:
        with pytest.raises(RuntimeError, match="does not exist"):
            _choose_engine(ENGINE_AUTO, "large-v3-turbo", str(tmp_path / "nope"))


class TestResolveModelDir:
    @pytest.fixture
    def fake_hub(self, monkeypatch):
        calls = []
        hub = types.ModuleType("huggingface_hub")

        def snapshot_download(**kw):
            calls.append(kw)
            if hub.fail:
                raise OSError("not in cache")
            return "/cache/snap"

        hub.fail = False
        hub.snapshot_download = snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
        return hub, calls

    def test_local_folder_passed_through(self, fake_hub, tmp_path) -> None:
        _, calls = fake_hub
        assert _mlxwhisper.resolve_model_dir(str(tmp_path), None, False) == str(tmp_path)
        assert calls == []

    def test_downloads_into_models_folder(self, fake_hub) -> None:
        _, calls = fake_hub
        out = _mlxwhisper.resolve_model_dir("mlx-community/whisper-large-v3-turbo", "/models", False)
        assert out == "/cache/snap"
        assert calls[0]["repo_id"] == "mlx-community/whisper-large-v3-turbo"
        assert calls[0]["cache_dir"] == "/models"
        assert calls[0]["local_files_only"] is False
        assert "weights.safetensors" in calls[0]["allow_patterns"]

    def test_offline_uses_cache_only(self, fake_hub) -> None:
        _, calls = fake_hub
        _mlxwhisper.resolve_model_dir("mlx-community/whisper-tiny-mlx", None, True)
        assert calls[0]["local_files_only"] is True

    def test_offline_miss_explains(self, fake_hub) -> None:
        hub, _ = fake_hub
        hub.fail = True
        with pytest.raises(RuntimeError, match="offline mode is on"):
            _mlxwhisper.resolve_model_dir("mlx-community/whisper-tiny-mlx", None, True)


class TestMlxTranscribe:
    def test_calls_mlx_and_converts(self, monkeypatch) -> None:
        fake = types.ModuleType("mlx_whisper")
        seen = {}

        def fake_transcribe(audio, **kw):
            seen["audio"] = audio
            seen.update(kw)
            return {
                "text": " Hello there. ",
                "language": "en",
                "segments": [
                    {"id": 0, "start": 0.0, "end": 1.5, "text": " Hello", "tokens": [1]},
                    {"id": 1, "start": 1.5, "end": 1.5, "text": "   "},
                    {"id": 2, "start": 2.0, "end": 1.9, "text": " there."},
                ],
            }

        fake.transcribe = fake_transcribe
        monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
        audio = np.zeros(16000, dtype=np.float32)
        out = _mlxwhisper.transcribe(audio, "/models/x")
        assert seen["audio"] is audio
        assert seen["path_or_hf_repo"] == "/models/x"
        assert seen["condition_on_previous_text"] is False
        assert out == {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": 1.5, "text": " Hello"},
                {"start": 2.0, "end": 2.0, "text": " there."},
            ],
        }

    def test_missing_language_defaults_to_en(self) -> None:
        assert _mlxwhisper.to_whisperx_result({"segments": []}) == {
            "segments": [], "language": "en",
        }


class TestSettings:
    def test_kwargs_carry_engine(self) -> None:
        cfg = types.SimpleNamespace(
            hf_token="", whisper_model="large-v3-turbo", whisper_model_path="",
            diarization_model_path="", models_dir="", offline_mode=False,
            transcription_engine="mlx",
        )
        assert transcription_kwargs(cfg)["engine"] == "mlx"

    def test_config_default_and_invalid(self) -> None:
        from mynah.config import Config

        assert Config().transcription_engine == "auto"
        assert Config(transcription_engine="cuda").transcription_engine == "auto"
        assert Config(transcription_engine="faster-whisper").transcription_engine == "faster-whisper"

    def test_backend_engine_labels_match_engines(self) -> None:
        from mynah import backend
        from mynah.config import _VALID_TRANSCRIPTION_ENGINES

        assert set(backend._ENGINE_LABELS) == set(transcription.ENGINES)
        assert _VALID_TRANSCRIPTION_ENGINES == set(transcription.ENGINES)


class TestPipelineWithMlx:
    """transcribe() on the MLX engine: MLX does the speech-to-text,
    WhisperX still aligns words, nothing loads faster-whisper."""

    def test_mlx_result_goes_through_alignment(self, monkeypatch, tmp_path, with_mlx) -> None:
        audio_path = tmp_path / "call_audio.wav"
        audio_path.write_bytes(b"RIFF")
        parts = tmp_path / "call_participants.json"
        parts.write_text(json.dumps({
            "initial_participants": ["Alice"],
            "participants_detailed": [{"id": "1", "name": "Alice"}],
        }), encoding="utf-8")

        monkeypatch.setattr(transcription, "whisperx_available", lambda: True)
        monkeypatch.setattr(transcription, "_ensure_ffmpeg_on_path", lambda: None)

        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = False
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        audio = np.zeros(16000 * 3, dtype=np.float32)
        fake_whisperx = MagicMock()
        fake_whisperx.load_audio.return_value = audio
        fake_whisperx.load_align_model.return_value = ("align-model", {"language": "en"})
        aligned_inputs = []

        def fake_align(segments, model, meta, audio_arg, device, return_char_alignments):
            aligned_inputs.append(segments)
            return {"segments": [
                {"start": 0.1, "end": 1.0, "text": "Hello there", "speaker": "Alice",
                 "words": [{"word": "Hello", "start": 0.1, "end": 0.5},
                           {"word": "there", "start": 0.6, "end": 1.0}]},
            ]}

        fake_whisperx.align.side_effect = fake_align
        monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)

        resolved = []
        monkeypatch.setattr(
            _mlxwhisper, "resolve_model_dir",
            lambda src, cache, offline: resolved.append((src, cache, offline)) or "/snap",
        )
        mlx_calls = []

        def fake_mlx_transcribe(a, model_dir):
            mlx_calls.append((a, model_dir))
            return {"segments": [{"start": 0.0, "end": 1.2, "text": " Hello there"}],
                    "language": "en"}

        monkeypatch.setattr(_mlxwhisper, "transcribe", fake_mlx_transcribe)

        out = transcription.transcribe(
            audio_path=audio_path, participants_path=parts,
            models_dir=str(tmp_path / "models"), offline=True,
        )

        fake_whisperx.load_model.assert_not_called()
        assert resolved == [("mlx-community/whisper-large-v3-turbo", str(tmp_path / "models"), True)]
        assert mlx_calls[0][0] is audio and mlx_calls[0][1] == "/snap"
        assert aligned_inputs == [[{"start": 0.0, "end": 1.2, "text": " Hello there"}]]
        text = out.read_text(encoding="utf-8")
        assert "Hello there" in text
