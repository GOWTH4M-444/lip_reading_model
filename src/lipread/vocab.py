"""Character vocabulary and GRID .align transcript parsing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence

BLANK_IDX: int = 0
BLANK_TOKEN: str = "<blank>"
CHARACTERS: tuple[str, ...] = tuple("abcdefghijklmnopqrstuvwxyz ")
VOCAB_SIZE: int = len(CHARACTERS) + 1  # 0=<blank>, 1..26=a-z, 27=' '

_IGNORED_ALIGN_WORDS = {"sil", "sp", ""}
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class WordAlignment:
    start_sample: int
    end_sample: int
    word: str


class Vocab:
    """Bidirectional character-level vocabulary for CTC lip reading."""

    def __init__(self, characters: Sequence[str] = CHARACTERS) -> None:
        self.blank_idx = BLANK_IDX
        self.blank_token = BLANK_TOKEN
        self.characters = tuple(characters)
        self.idx_to_char: dict[int, str] = {self.blank_idx: self.blank_token}
        self.char_to_idx: dict[str, int] = {}
        for idx, ch in enumerate(self.characters, start=1):
            self.idx_to_char[idx] = ch
            self.char_to_idx[ch] = idx
        self.size = len(self.idx_to_char)

    def normalize_text(self, text: str) -> str:
        """Lowercase, keep valid characters only, and collapse whitespace."""
        lowered = text.lower().strip()
        filtered = "".join(ch if ch in self.char_to_idx else " " for ch in lowered)
        return _WHITESPACE_RE.sub(" ", filtered).strip()

    def encode(self, text: str) -> list[int]:
        """Encode normalized text into CTC target label indices."""
        normalized = self.normalize_text(text)
        return [self.char_to_idx[ch] for ch in normalized if ch in self.char_to_idx]

    def decode(self, indices: Sequence[int], skip_blank: bool = True) -> str:
        """Convert token indices back into text."""
        chars: list[str] = []
        for idx in indices:
            idx_int = int(idx)
            if idx_int == self.blank_idx:
                if not skip_blank:
                    chars.append(self.blank_token)
                continue
            ch = self.idx_to_char.get(idx_int)
            if ch is not None:
                chars.append(ch)
        return "".join(chars)

    def ctc_collapse(self, indices: Sequence[int]) -> str:
        """Collapse repeated consecutive tokens then strip CTC blank tokens."""
        collapsed: list[int] = []
        prev: int | None = None
        for idx in indices:
            idx_int = int(idx)
            if idx_int != prev:
                if idx_int != self.blank_idx:
                    collapsed.append(idx_int)
                prev = idx_int
        return self.decode(collapsed, skip_blank=True)


DEFAULT_VOCAB = Vocab()


def parse_align_text(raw_text: str) -> tuple[str, list[WordAlignment]]:
    """Parse GRID .align contents into normalized phrase and word timings."""
    alignments: list[WordAlignment] = []
    words: list[str] = []
    for raw_line in raw_text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 3:
            continue
        try:
            start = int(parts[0])
            end = int(parts[1])
        except ValueError:
            continue
        word = parts[2].strip().lower()
        if word in _IGNORED_ALIGN_WORDS:
            continue
        alignments.append(WordAlignment(start_sample=start, end_sample=end, word=word))
        words.append(word)

    transcript = DEFAULT_VOCAB.normalize_text(" ".join(words))
    return transcript, alignments


def parse_align_file(align_path: str | Path) -> tuple[str, list[WordAlignment]]:
    """Read and parse a .align file from disk."""
    content = Path(align_path).read_text(encoding="utf-8", errors="replace")
    return parse_align_text(content)
