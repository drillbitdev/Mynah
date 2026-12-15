"""Whisper on the Apple GPU via mlx-whisper (Apple Silicon Macs only).

faster-whisper (CTranslate2), which WhisperX uses for the speech-to-text
step, has no Apple GPU backend, so on a Mac it runs on the CPU. This
module runs that one step with mlx-whisper instead and hands back a
result in the shape WhisperX's own `model.transcribe()` returns, so word
alignment and speaker labelling in transcription.py stay unchanged.

Nothing here imports mlx at module load: the module is importable on
every platform (and in CI) and only touches mlx_whisper when asked to
transcribe.
"""
from __future__ import annotations

import importlib.util
import logging
import platform
import sys
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# Whisper model names from Settings (faster-whisper's names) mapped to
# the matching MLX conversion on the Hugging Face hub. Names absent here
# (distil-small.en, distil-large-v2) have no MLX conversion; auto mode
# uses faster-whisper for them.
MLX_MODEL_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "tiny.en": "mlx-community/whisper-tiny.en-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "base.en": "mlx-community/whisper-base.en-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "small.en": "mlx-community/whisper-small.en-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "medium.en": "mlx-community/whisper-medium.en-mlx",
    # faster-whisper resolves bare "large" to large-v3.
    "large": "mlx-community/whisper-large-v3-mlx",
    "large-v1": "mlx-community/whisper-large-v1-mlx",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "distil-medium.en": "mlx-community/distil-whisper-medium.en",
    "distil-large-v3": "mlx-community/distil-whisper-large-v3",
}

# Hub organisation whose repos are MLX conversions; a custom
# "org/repo" model name from it is run with MLX in auto mode.
MLX_HUB_ORG = "mlx-community"

# Files mlx_whisper.load_models.load_model reads from a model folder
# (the tokenizer is bundled with the package). Older conversions ship
# weights.npz instead of weights.safetensors.
_MLX_WEIGHT_FILES = ("weights.safetensors", "weights.npz")
_DOWNLOAD_PATTERNS = ["config.json", *_MLX_WEIGHT_FILES]


def is_apple_silicon() -> bool:
    # platform.machine() is x86_64 under Rosetta, where mlx can't run.
    return sys.platform == "darwin" and platform.machine() == "arm64"


def mlx_available() -> bool:
    """True on an Apple Silicon Mac with mlx-whisper installed."""
    if not is_apple_silicon():
        return False
    try:
        return importlib.util.find_spec("mlx_whisper") is not None
    except (ImportError, ValueError):
        return False


def is_mlx_model_dir(path: Path) -> bool:
    return (path / "config.json").is_file() and any(
        (path / f).is_file() for f in _MLX_WEIGHT_FILES
    )


def mlx_repo_for(model_name: str) -> Optional[str]:
    """The MLX hub repo for a Settings model name, or None if there is none."""
    name = model_name.strip()
    if name in MLX_MODEL_REPOS:
        return MLX_MODEL_REPOS[name]
    if name.startswith(MLX_HUB_ORG + "/"):
        return name
    return None


def resolve_model_dir(
    source: str, cache_dir: Optional[str], offline: bool,
) -> str:
    """Return a local folder holding the MLX model `source`.

    `source` is either a local folder or a hub repo id. mlx_whisper would
    download a repo itself, but only into the default Hugging Face cache
    and without an offline switch, so we fetch it here instead: into the
    Models folder when one is set, and from the local cache only when
    offline mode is on.
    """
    p = Path(source)
    if p.is_absolute():
        return str(p)
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(
            repo_id=source,
            cache_dir=cache_dir,
            local_files_only=offline,
            allow_patterns=_DOWNLOAD_PATTERNS,
        )
    except Exception as e:
        if offline:
            raise RuntimeError(
                f"MLX Whisper model {source} is not downloaded yet and offline "
                f"mode is on. Turn offline mode off once to download it, or "
                f"pick a local MLX model folder."
            ) from e
        raise


def transcribe(audio, model_dir: str) -> dict:
    """Transcribe 16 kHz mono float32 `audio` with the MLX model in `model_dir`.

    Returns {"segments": [{"start", "end", "text"}], "language"}: the
    shape whisperx.align() consumes.
    """
    import mlx_whisper

    raw = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=model_dir,
        # Match WhisperX's default ASR options: not feeding the previous
        # window's text back in stops one hallucination from repeating
        # through the rest of the recording.
        condition_on_previous_text=False,
        verbose=None,
    )
    return to_whisperx_result(raw)


def to_whisperx_result(raw: dict) -> dict:
    """Keep only what whisperx.align() reads; drop empty segments."""
    segments = []
    for seg in raw.get("segments") or []:
        text = str(seg.get("text") or "")
        if not text.strip():
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        if end < start:
            end = start
        segments.append({"start": start, "end": end, "text": text})
    return {"segments": segments, "language": raw.get("language") or "en"}
