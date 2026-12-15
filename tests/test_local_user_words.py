"""Tests for _label_local_user_words: word-level correction of the local
user's speaker labels from the mic channel of a channel-split recording."""
from __future__ import annotations

import numpy as np
import pytest

from mynah.transcription import _label_local_user_words

RATE = 16000
SECONDS = 12


def _track(*spans, amp=0.2, seed=0):
    """A noise-floor track with a 220 Hz tone during each (start, end)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1e-4, RATE * SECONDS).astype(np.float32)
    t = np.arange(RATE * SECONDS) / RATE
    for a, b in spans:
        sl = slice(int(a * RATE), int(b * RATE))
        x[sl] += (amp * np.sin(2 * np.pi * 220 * t[sl])).astype(np.float32)
    return x


def _word(start, end, speaker=None, text="w"):
    w = {"word": text, "start": start, "end": end}
    if speaker is not None:
        w["speaker"] = speaker
    return w


def _run(words, left, right, intervals):
    seg = {"start": words[0]["start"], "end": words[-1]["end"], "speaker": "x", "words": words}
    changed = _label_local_user_words([seg], left, right, "me", intervals)
    return seg, changed


# Local user "me" speaks 2.0-4.0 s; Discord's events for them arrive late
# (2.4) and linger (5.4). "bob" speaks 5.0-7.0 s; his event is late too.
MIC = _track((2.0, 4.0))
DISCORD = _track((5.0, 7.0), seed=1)
INTERVALS = [(2.4, 5.4, "me"), (5.3, 7.4, "bob")]


class TestLocalUserWords:
    def test_first_word_before_late_event_becomes_user(self) -> None:
        seg, changed = _run([_word(2.05, 2.35)], MIC, DISCORD, INTERVALS)
        assert seg["words"][0]["speaker"] == "me" and changed == 1

    def test_words_inside_users_interval_unchanged(self) -> None:
        seg, changed = _run([_word(2.6, 3.0, "me")], MIC, DISCORD, INTERVALS)
        assert seg["words"][0]["speaker"] == "me" and changed == 0

    def test_lingering_user_interval_handed_to_next_speaker(self) -> None:
        # 5.05-5.25: Discord still says "me", but the mic is silent and
        # Bob's (late) interval starts at 5.3.
        seg, changed = _run([_word(5.05, 5.25, "me")], MIC, DISCORD, INTERVALS)
        assert seg["words"][0]["speaker"] == "bob" and changed == 1

    def test_lingering_with_nobody_else_kept(self) -> None:
        seg, _ = _run([_word(4.2, 4.4, "me")], MIC, DISCORD, [(2.4, 5.4, "me")])
        assert seg["words"][0]["speaker"] == "me"

    def test_bleed_into_mic_does_not_steal_others_words(self) -> None:
        # Bob's voice leaks into the mic (laptop speakers), no user event near.
        mic = _track((2.0, 4.0)) + _track((5.0, 7.0), amp=0.02, seed=2)
        seg, changed = _run([_word(6.0, 6.3, "bob")], mic, DISCORD, INTERVALS)
        assert seg["words"][0]["speaker"] == "bob" and changed == 0

    def test_user_cutting_in_over_open_interval(self) -> None:
        # Bob's interval lingers to 9.6 after he stops at 9.0; the user
        # starts at 9.1 and their event comes at 9.5.
        mic = _track((9.1, 10.5))
        discord = _track((8.0, 9.0), seed=1)
        intervals = [(8.3, 9.6, "bob"), (9.5, 11.0, "me")]
        seg, _ = _run([_word(9.15, 9.45, "bob")], mic, discord, intervals)
        assert seg["words"][0]["speaker"] == "me"

    def test_unlabelled_word_with_quiet_discord_becomes_user(self) -> None:
        mic = _track((10.0, 10.5))
        seg, _ = _run([_word(10.1, 10.4)], mic, DISCORD, [])
        assert seg["words"][0]["speaker"] == "me"

    def test_unlabelled_word_while_discord_active_left_alone(self) -> None:
        mic = _track((6.0, 6.5), amp=0.02)  # bleed, no events at all
        seg, _ = _run([_word(6.1, 6.4)], mic, DISCORD, [])
        assert "speaker" not in seg["words"][0]

    def test_silent_mic_unlabelled_word_left_alone(self) -> None:
        seg, changed = _run([_word(11.0, 11.3)], MIC, DISCORD, INTERVALS)
        assert "speaker" not in seg["words"][0] and changed == 0

    def test_segment_label_follows_majority_after_changes(self) -> None:
        words = [_word(2.05, 2.2), _word(2.2, 2.35), _word(6.0, 6.3, "bob")]
        seg, _ = _run(words, MIC, DISCORD, INTERVALS)
        assert seg["speaker"] == "me"

    def test_words_without_timings_skipped(self) -> None:
        seg = {"start": 0, "end": 1, "speaker": "bob",
               "words": [{"word": "uh"}, "junk", {"word": "x", "start": None, "end": 1}]}
        assert _label_local_user_words([seg], MIC, DISCORD, "me", INTERVALS) == 0

    def test_empty_audio_is_a_no_op(self) -> None:
        seg = {"words": [_word(0.1, 0.2)]}
        empty = np.zeros(0, dtype=np.float32)
        assert _label_local_user_words([seg], empty, empty, "me", INTERVALS) == 0

    @pytest.mark.parametrize("lag", [0.3, 0.5, 0.8])
    def test_typical_discord_lags_recovered(self, lag) -> None:
        seg, _ = _run([_word(2.05, 2.25)], MIC, DISCORD, [(2.0 + lag, 4.3, "me")])
        assert seg["words"][0]["speaker"] == "me"
