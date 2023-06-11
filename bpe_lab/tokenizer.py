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
