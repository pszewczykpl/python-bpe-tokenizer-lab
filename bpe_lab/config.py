"""TOML configuration loader built on Python 3.11's stdlib tomllib."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib


DEFAULT_SPLIT_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)"
    r"| ?[A-Za-zÀ-ɏḀ-ỿ]+"
    r"| ?[0-9]+"
    r"| ?[^sA-Za-z0-9À-ɏḀ-ỿ]+"
    r"|s+(?!S)"
    r"|s+"
)


@dataclass(slots=True)
class TokenizerConfig:
    """Validated training and encoding configuration for BPETokenizer."""

    vocab_size: int = 384
    min_pair_frequency: int = 2
    special_tokens: tuple[str, ...] = ("<|bos|>", "<|eos|>", "<|pad|>")
    split_pattern: str = DEFAULT_SPLIT_PATTERN
    extra_metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256 (got {self.vocab_size})")
        if self.min_pair_frequency < 1:
            raise ValueError(
                f"min_pair_frequency must be >= 1 (got {self.min_pair_frequency})"
            )
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("special_tokens must not contain duplicates")
        if not self.split_pattern:
            raise ValueError("split_pattern must not be empty")


def load_config(path: str | Path) -> TokenizerConfig:
    """Load and validate a TokenizerConfig from a TOML file."""
    raw_bytes = Path(path).read_bytes()
    data = tomllib.loads(raw_bytes.decode("utf-8"))
    section = data.get("tokenizer", data)

    vocab_size = int(section.get("vocab_size", 384))
    min_pair_frequency = int(section.get("min_pair_frequency", 2))
    raw_special = section.get("special_tokens", ["<|bos|>", "<|eos|>", "<|pad|>"])
    if not isinstance(raw_special, list) or not all(isinstance(t, str) for t in raw_special):
        raise ValueError("special_tokens must be a list of strings")

    split_pattern = str(section.get("split_pattern", DEFAULT_SPLIT_PATTERN))
    metadata_raw = data.get("metadata", {})
    metadata = {str(k): str(v) for k, v in metadata_raw.items()} if isinstance(metadata_raw, dict) else {}

    return TokenizerConfig(
        vocab_size=vocab_size,
        min_pair_frequency=min_pair_frequency,
        special_tokens=tuple(raw_special),
        split_pattern=split_pattern,
        extra_metadata=metadata,
    )
