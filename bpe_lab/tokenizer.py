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
        self._compiled_pattern = re.compile(self.config.split_pattern)
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}
        self.history: list[MergeStep] = []
        self._register_special_tokens()

    def _register_special_tokens(self) -> None:
        self.special_tokens.clear()
        self.inverse_special_tokens.clear()
        next_id = 256 + len(self.merges)
        for token in self.config.special_tokens:
            self.special_tokens[token] = next_id
            self.inverse_special_tokens[next_id] = token
            next_id += 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_tokens)

    def pretokenize(self, text: str) -> list[str]:
        """Split text into pre-tokenization chunks so merges respect word boundaries."""
        if not text:
            return []
        return self._compiled_pattern.findall(text)

    def train(self, text: str) -> list[MergeStep]:
        """Train BPE merge rules over pre-tokenized UTF-8 byte chunks."""
        self.merges.clear()
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.history.clear()

        chunks = self.pretokenize(text)
        sequences = [list(chunk.encode("utf-8")) for chunk in chunks]
        max_merges = max(0, self.config.vocab_size - 256 - len(self.config.special_tokens))

        for step in range(1, max_merges + 1):
            counts = count_pairs(sequences)
            if not counts:
                break
            best_pair, best_freq = select_best_pair(counts)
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

        self._register_special_tokens()
        return list(self.history)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        tokens = list(chunk_bytes)
        while len(tokens) >= 2:
            pairs = {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}
            best_pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if best_pair not in self.merges:
                break
            tokens = apply_merge(tokens, best_pair, self.merges[best_pair])
        return tokens

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self.pretokenize(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if not allow_special or not self.special_tokens:
            return self._encode_ordinary(text)

        special_pattern = "(" + "|".join(re.escape(tok) for tok in self.special_tokens) + ")"
        parts = re.split(special_pattern, text)
        ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = False) -> str:
        chunks: list[bytes] = []
        for token_id in ids:
            if token_id in self.vocab:
                chunks.append(self.vocab[token_id])
            elif token_id in self.inverse_special_tokens:
                if not skip_special:
                    chunks.append(self.inverse_special_tokens[token_id].encode("utf-8"))
            else:
                raise KeyError(f"Unknown token id: {token_id}")
        return b"".join(chunks).decode("utf-8", errors="strict")

    def save(self, path: str | Path) -> None:
        """Persist tokenizer configuration, merges, and special tokens as JSON."""
        payload = {
            "schema_version": SCHEMA_VERSION,
            "config": {
                "vocab_size": self.config.vocab_size,
                "min_pair_frequency": self.config.min_pair_frequency,
                "special_tokens": list(self.config.special_tokens),
                "split_pattern": self.config.split_pattern,
            },
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Restore a trained BPETokenizer from a versioned JSON file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        version = payload.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version: {version}")

        cfg_data = payload.get("config")
        if not isinstance(cfg_data, dict):
            raise ValueError("Model JSON is missing 'config' section")

        config = TokenizerConfig(
            vocab_size=int(cfg_data["vocab_size"]),
            min_pair_frequency=int(cfg_data["min_pair_frequency"]),
            special_tokens=tuple(cfg_data["special_tokens"]),
            split_pattern=str(cfg_data["split_pattern"]),
        )
        tokenizer = cls(config=config)
        tokenizer.merges.clear()
        tokenizer.vocab = {i: bytes([i]) for i in range(256)}
        for a, b, new_id in payload.get("merges", []):
            pair = (int(a), int(b))
            tid = int(new_id)
            if pair[0] not in tokenizer.vocab or pair[1] not in tokenizer.vocab:
                raise ValueError(f"Corrupt merge table references unknown token id in {pair}")
            tokenizer.merges[pair] = tid
            tokenizer.vocab[tid] = tokenizer.vocab[pair[0]] + tokenizer.vocab[pair[1]]

        tokenizer.special_tokens = {
            str(k): int(v) for k, v in payload.get("special_tokens", {}).items()
        }
        tokenizer.inverse_special_tokens = {v: k for k, v in tokenizer.special_tokens.items()}
        return tokenizer
