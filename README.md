# python-bpe-tokenizer-lab

An educational, zero-dependency **Byte-Pair Encoding (BPE)** tokenizer built from scratch in **Python 3.11**.

Designed to demystify modern subword tokenization used in LLMs without pulling in heavy ML frameworks. Uses Python 3.11 stdlib features (`tomllib`, `typing.Self`, `@dataclass(slots=True)`, `match`/`case`) and operates on raw UTF-8 bytes (`0..255`) so every valid Unicode string — including Polish diacritics, source code, and emoji — round-trips with zero out-of-vocabulary (`UNK`) errors.
