"""Terminal merge trace visualizer for educational inspection of BPE training."""

from __future__ import annotations

from bpe_lab.tokenizer import BPETokenizer, MergeStep


def format_token_bytes(raw: bytes) -> str:
    """Render token bytes as printable UTF-8 when valid, otherwise escaped hex."""
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "0x" + raw.hex()

    escaped = (
        decoded.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f"'{escaped}'"
