"""Byte-level Byte-Pair Encoding (BPE) tokenizer implemented from scratch."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Self

from bpe_lab.config import TokenizerConfig


SCHEMA_VERSION = 1


@dataclass(slots=True, frozen=True)
class MergeStep:
    """Recorded merge operation produced during BPE training."""

    step: int
    pair: tuple[int, int]
    new_token_id: int
    frequency: int
    merged_bytes: bytes
    tokens_after: int


def count_pairs(sequences: list[list[int]]) -> Counter[tuple[int, int]]:
    """Count adjacent token pairs across all token sequences."""
    counts: Counter[tuple[int, int]] = Counter()
    for seq in sequences:
        for idx in range(len(seq) - 1):
            counts[(seq[idx], seq[idx + 1])] += 1
    return counts


def select_best_pair(counts: Counter[tuple[int, int]]) -> tuple[tuple[int, int], int]:
    """Select highest-frequency pair with deterministic lexicographical tie-breaking."""
    best_pair = min(counts.keys(), key=lambda p: (-counts[p], p))
    return best_pair, counts[best_pair]
