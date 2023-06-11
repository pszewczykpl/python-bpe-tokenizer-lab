"""Compression and round-trip integrity benchmarks across language and code corpora."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bpe_lab.config import TokenizerConfig
from bpe_lab.tokenizer import BPETokenizer


@dataclass(slots=True, frozen=True)
class CorpusMetrics:
    """Compression statistics for a single corpus evaluation."""

    name: str
    utf8_bytes: int
    token_count: int
    compression_ratio: float
    bytes_per_token: float
    round_trip_ok: bool
