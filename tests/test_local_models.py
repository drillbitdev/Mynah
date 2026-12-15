"""Tests for local / offline model support in transcription.py."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

from mynah import transcription
from mynah.transcription import (
    _hf_offline,
    _pick_device,
    _validate_local_model_dir,
    transcription_kwargs,
)


class TestValidateLocalModelDir:
    def test_valid_folder_accepted(self, tmp_path: Path) -> None:
        (tmp_path / "model.bin").write_bytes(b"x")
        assert _validate_local_model_dir(str(tmp_path), "model.bin", "Whisper model") == tmp_path

    def test_tilde_expanded(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / "m").mkdir()
        (tmp_path / "m" / "model.bin").write_bytes(b"x")
        assert _validate_local_model_dir("~/m", "model.bin", "Whisper model") == tmp_path / "m"

    @pytest.mark.parametrize("bad", ["", "   ", None])
    def test_empty_rejected(self, bad) -> None:
        with pytest.raises(RuntimeError, match="empty"):
            _validate_local_model_dir(bad, "model.bin", "Whisper model")  # type: ignore[arg-type]

    def test_relative_rejected(self) -> None:
        with pytest.raises(RuntimeError, match="absolute"):
            _validate_local_model_dir("models/whisper", "model.bin", "Whisper model")

    def test_missing_folder_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="does not exist"):
            _validate_local_model_dir(str(tmp_path / "nope"), "model.bin", "Whisper model")

    def test_wrong_kind_of_folder_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="config.yaml"):
            _validate_local_model_dir(str(tmp_path), "config.yaml", "Diarization model")


class TestHfOffline:
    def test_disabled_changes_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        with _hf_offline(False):
            assert "HF_HUB_OFFLINE" not in os.environ

    def test_sets_and_restores_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
        with _hf_offline(True):
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
        assert "HF_HUB_OFFLINE" not in os.environ
        assert os.environ["TRANSFORMERS_OFFLINE"] == "0"

    def test_patches_already_imported_hub_constant(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = types.ModuleType("huggingface_hub.constants")
        fake.HF_HUB_OFFLINE = False
        monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake)
        with _hf_offline(True):
            assert fake.HF_HUB_OFFLINE is True
        assert fake.HF_HUB_OFFLINE is False

    def test_restores_after_exception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        with pytest.raises(ValueError):
            with _hf_offline(True):
                raise ValueError
        assert "HF_HUB_OFFLINE" not in os.environ


class TestPickDevice:
    def _torch(self, cuda: bool):
        return types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: cuda))

    def test_gpu_uses_float16(self) -> None:
        assert _pick_device(self._torch(True)) == ("cuda", "float16")

    def test_cpu_uses_int8(self) -> None:
        assert _pick_device(self._torch(False)) == ("cpu", "int8")


class TestTranscriptionKwargs:
    def _cfg(self, **kw):
        base = dict(
            hf_token="", whisper_model="large-v3-turbo", whisper_model_path="",
            diarization_model_path="", models_dir="", offline_mode=False,
        )
        base.update(kw)
        return types.SimpleNamespace(**base)

    def test_defaults_match_historical_behaviour(self) -> None:
        assert transcription_kwargs(self._cfg()) == {
            "hf_token": None,
            "model_name": "large-v3-turbo",
            "whisper_model_path": None,
            "diarization_model_path": None,
            "models_dir": None,
            "offline": False,
            "engine": "auto",
        }

    def test_local_settings_passed_through(self) -> None:
        kw = transcription_kwargs(self._cfg(
            whisper_model_path="/m/w", diarization_model_path="/m/d",
            models_dir="/m", offline_mode=True,
        ))
        assert kw["whisper_model_path"] == "/m/w"
        assert kw["diarization_model_path"] == "/m/d"
        assert kw["models_dir"] == "/m"
        assert kw["offline"] is True


class TestTranscribeWiring:
    """transcribe() validates local paths, then hands resolved sources to
    _transcribe inside the offline context — without loading any model."""

    @pytest.fixture
    def captured(self, monkeypatch: pytest.MonkeyPatch) -> dict:
        seen: dict = {}

        def fake_impl(**kw):
            seen.update(kw)
            seen["offline_env"] = os.environ.get("HF_HUB_OFFLINE")
            return Path("out.txt")

        monkeypatch.setattr(transcription, "whisperx_available", lambda: True)
        monkeypatch.setattr(transcription, "_ensure_ffmpeg_on_path", lambda: None)
        monkeypatch.setattr(transcription, "_transcribe", fake_impl)
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        return seen

    def test_local_whisper_folder_overrides_model_name(self, tmp_path: Path, captured: dict) -> None:
        (tmp_path / "model.bin").write_bytes(b"x")
        transcription.transcribe(
            Path("a.wav"), Path("p.json"),
            model_name="large-v3", whisper_model_path=str(tmp_path),
        )
        assert captured["whisper_source"] == str(tmp_path)

    def test_model_name_still_validated_without_local_folder(self, captured: dict) -> None:
        with pytest.raises(RuntimeError, match="Unsupported"):
            transcription.transcribe(Path("a.wav"), Path("p.json"), model_name="/etc/passwd")

    def test_bad_diarization_folder_fails_fast(self, tmp_path: Path, captured: dict) -> None:
        with pytest.raises(RuntimeError, match="config.yaml"):
            transcription.transcribe(
                Path("a.wav"), Path("p.json"), diarization_model_path=str(tmp_path),
            )
        assert captured == {}

    def test_models_dir_created_and_passed(self, tmp_path: Path, captured: dict) -> None:
        target = tmp_path / "models"
        transcription.transcribe(Path("a.wav"), Path("p.json"), models_dir=str(target))
        assert target.is_dir()
        assert captured["cache_dir"] == str(target)

    def test_relative_models_dir_rejected(self, captured: dict) -> None:
        with pytest.raises(RuntimeError, match="absolute"):
            transcription.transcribe(Path("a.wav"), Path("p.json"), models_dir="models")

    def test_offline_applies_during_transcription_only(self, captured: dict) -> None:
        transcription.transcribe(Path("a.wav"), Path("p.json"), offline=True)
        assert captured["offline"] is True
        assert captured["offline_env"] == "1"
        assert "HF_HUB_OFFLINE" not in os.environ
