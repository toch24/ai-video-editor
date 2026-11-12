"""Caption cues keep every word and respect the line limits."""

from __future__ import annotations

import itertools
import random

from ai_video_editor.rendering.captions import build_cues

WORDS = ["the", "to", "noodles", "international", "consequences", "extraordinarily", "a",
         "water", "boil", "channel", "welcome", "back", "first", "we", "are"]


def _check(text: str, max_chars: int, max_lines: int) -> None:
    cues = build_cues([(1.0, 9.0, text)], max_chars=max_chars, max_lines=max_lines)
    assert " ".join(c.text.replace("\n", " ") for c in cues).split() == text.split()
    for cue in cues:
        lines = cue.text.split("\n")
        assert len(lines) <= max_lines
        # Only a single word longer than a line may exceed it.
        assert all(len(line) <= max_chars or " " not in line for line in lines)
    assert cues[0].start == 1.0 and abs(cues[-1].end - 9.0) < 0.01
    assert all(a.end == b.start for a, b in itertools.pairwise(cues))


def test_reported_sentence_keeps_its_last_word() -> None:
    # 84 characters fit 42 x 2 by count but need three lines once wrapped at word edges.
    text = ("the a a the water consequences international to extraordinarily the the the "
            "boil the a international a the boil international")
    _check(text, 42, 2)


def test_random_sentences_never_lose_words() -> None:
    rng = random.Random(7)
    for _ in range(500):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 40)))
        _check(text, 42, 2)
        _check(text, 12, 1)
