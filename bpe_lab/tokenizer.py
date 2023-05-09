"""Byte-level Byte-Pair Encoding (BPE) tokenizer implemented from scratch."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from bpe_lab.config import TokenizerConfig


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


def apply_merge(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping occurrences of pair in seq with new_id."""
    if len(seq) < 2:
        return seq[:]
    merged: list[int] = []
    i = 0
    a, b = pair
    limit = len(seq)
    while i < limit:
        if i + 1 < limit and seq[i] == a and seq[i + 1] == b:
            merged.append(new_id)
            i += 2
        else:
            merged.append(seq[i])
            i += 1
    return merged


class BPETokenizer:
    """Educational byte-level BPE tokenizer with full UTF-8 coverage."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.history: list[MergeStep] = []

    def train(self, text: str) -> list[MergeStep]:
        """Train BPE merge rules directly on UTF-8 bytes of text."""
        self.merges.clear()
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.history.clear()

        sequences = [list(text.encode("utf-8"))]
        num_merges = self.config.vocab_size - 256

        for step in range(1, num_merges + 1):
            counts = count_pairs(sequences)
            if not counts:
                break
            best_pair, best_freq = counts.most_common(1)[0]
            if best_freq < self.config.min_pair_frequency:
                break

            new_id = 256 + len(self.merges)
            self.merges[best_pair] = new_id
            merged_bytes = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            self.vocab[new_id] = merged_bytes
            sequences = [apply_merge(seq, best_pair, new_id) for seq in sequences]

            self.history.append(
                MergeStep(
                    step=step,
                    pair=best_pair,
                    new_token_id=new_id,
                    frequency=best_freq,
                    merged_bytes=merged_bytes,
                    tokens_after=sum(len(s) for s in sequences),
                )
            )
        return list(self.history)

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for pair, new_id in self.merges.items():
            tokens = apply_merge(tokens, pair, new_id)
        return tokens

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[token_id] for token_id in ids)
        return raw.decode("utf-8", errors="replace")
