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


def load_sample_corpora(samples_dir: str | Path) -> dict[str, str]:
    """Load polish.txt, english.txt, and code.txt from a samples directory."""
    root = Path(samples_dir)
    corpora: dict[str, str] = {}
    for label, filename in (("polish", "polish.txt"), ("english", "english.txt"), ("code", "code.txt")):
        path = root / filename
        if path.exists():
            corpora[label] = path.read_text(encoding="utf-8")
    return corpora


def format_benchmark_table(metrics: list[CorpusMetrics]) -> str:
    """Format benchmark results as an aligned plain-text table."""
    lines = [
        f"{'Corpus':<12} {'UTF-8 Bytes':>11} {'Tokens':>8} {'Ratio':>8} {'Bytes/Tok':>10} {'RoundTrip':>10}",
        "-" * 65,
    ]
    for m in metrics:
        rt = "OK" if m.round_trip_ok else "FAIL"
        lines.append(
            f"{m.name:<12} {m.utf8_bytes:>11} {m.token_count:>8} {m.compression_ratio:>7.2f}x {m.bytes_per_token:>10.2f} {rt:>10}"
        )
    return "\n".join(lines)
