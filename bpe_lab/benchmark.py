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


def evaluate_corpus(name: str, text: str, tokenizer: BPETokenizer) -> CorpusMetrics:
    """Encode and decode text, returning compression ratio and round-trip parity."""
    utf8_bytes = len(text.encode("utf-8"))
    encoded = tokenizer.encode(text, allow_special=False)
    decoded = tokenizer.decode(encoded)
    token_count = len(encoded)
    ratio = (utf8_bytes / token_count) if token_count > 0 else 1.0
    bytes_per_token = (utf8_bytes / token_count) if token_count > 0 else 0.0
    return CorpusMetrics(
        name=name,
        utf8_bytes=utf8_bytes,
        token_count=token_count,
        compression_ratio=ratio,
        bytes_per_token=bytes_per_token,
        round_trip_ok=(decoded == text),
    )


def run_benchmarks(
    corpora: dict[str, str],
    config: TokenizerConfig | None = None,
) -> list[CorpusMetrics]:
    """Train a shared tokenizer on all corpora combined and evaluate each corpus."""
    combined = "\n".join(corpora.values())
    tokenizer = BPETokenizer(config=config)
    tokenizer.train(combined)
    return [evaluate_corpus(name, text, tokenizer) for name, text in corpora.items()]
