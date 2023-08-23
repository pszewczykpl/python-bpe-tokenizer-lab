# python-bpe-tokenizer-lab

An educational, zero-dependency **Byte-Pair Encoding (BPE)** tokenizer built from scratch in **Python 3.11**.

Designed to demystify modern subword tokenization used in LLMs without pulling in heavy ML frameworks. Uses Python 3.11 stdlib features (`tomllib`, `typing.Self`, `@dataclass(slots=True)`, `match`/`case`) and operates on raw UTF-8 bytes (`0..255`) so every valid Unicode string — including Polish diacritics, source code, and emoji — round-trips with zero out-of-vocabulary (`UNK`) errors.

## Architecture

```text
Input Text
   │
   ▼
Pre-tokenizer (regex word/number/punctuation splitter)
   │
   ▼
UTF-8 Byte Encoding (base vocabulary: 0..255)
   │
   ▼
Iterative Pair Counting + Deterministic Tie-Breaking ──► Merge Table (JSON v1)
   │                                                          │
   ├──► Terminal Merge Trace Visualizer (visualizer.py)       │
   └──► Cross-Corpus Compression Benchmark (benchmark.py)     ▼
                                                       encode() / decode()
```

## Features

- **Pure Python 3.11 stdlib**: Zero external dependencies.
- **TOML configuration (`tomllib`)**: Configure `vocab_size`, `min_pair_frequency`, `special_tokens`, and `split_pattern` via `samples/bpe.toml`.
- **Deterministic tie-breaking**: Reproducible merge order across runs.
- **Versioned JSON serialization**: `save()` / `BPETokenizer.load() -> Self` with integrity checks.
- **Step-by-step terminal trace**: Inspect merged byte pairs, printable UTF-8 rendering, and compression ratio at every merge step.
- **Built-in Polish / English / code benchmarks**: Compare UTF-8 byte compression and verify strict round-trip integrity across `samples/polish.txt`, `samples/english.txt`, and `samples/code.txt`.

## Quick Start

```sh
# Run the full unittest suite
python3 -m unittest discover -s tests -v

# Inspect step-by-step BPE merges on Polish prose
python3 -m bpe_lab trace --input samples/polish.txt --vocab-size 310 --steps 12

# Compare compression ratios across Polish, English, and source code
python3 -m bpe_lab bench --samples-dir samples --config samples/bpe.toml

# Train, save, encode, and decode via CLI
python3 -m bpe_lab train --input samples/english.txt --output /tmp/bpe.json --config samples/bpe.toml
python3 -m bpe_lab encode --model /tmp/bpe.json --text "Byte-Pair Encoding"
python3 -m bpe_lab decode --model /tmp/bpe.json --ids "66,121,116,101"
```

## License

MIT — see [LICENSE](LICENSE).
