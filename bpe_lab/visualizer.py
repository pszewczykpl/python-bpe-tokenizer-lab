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


def render_merge_trace(
    tokenizer: BPETokenizer,
    sample_text: str,
    *,
    max_steps: int = 15,
) -> str:
    """Render a step-by-step merge table and tokenized preview for sample_text."""
    raw_bytes_len = len(sample_text.encode("utf-8"))
    lines: list[str] = [
        f"BPE Merge Trace (vocab={tokenizer.vocab_size}, merges={len(tokenizer.history)}, raw_bytes={raw_bytes_len})",
        "-" * 78,
        f"{'Step':>4}  {'Pair':<14} {'NewID':>5}  {'Freq':>5}  {'Merged Token':<24} {'Ratio':>7}",
        "-" * 78,
    ]

    shown: list[MergeStep] = tokenizer.history[:max_steps]
    for step in shown:
        pair_label = f"({step.pair[0]},{step.pair[1]})"
        token_label = format_token_bytes(step.merged_bytes)
        ratio = (raw_bytes_len / step.tokens_after) if step.tokens_after > 0 else 1.0
        lines.append(
            f"{step.step:>4}  {pair_label:<14} {step.new_token_id:>5}  {step.frequency:>5}  {token_label:<24} {ratio:>6.2f}x"
        )

    if len(tokenizer.history) > max_steps:
        lines.append(f"... ({len(tokenizer.history) - max_steps} more merges omitted)")

    encoded = tokenizer.encode(sample_text)
    rendered_tokens = [
        format_token_bytes(tokenizer.vocab[tid])
        if tid in tokenizer.vocab
        else tokenizer.inverse_special_tokens.get(tid, f"<{tid}>")
        for tid in encoded[:32]
    ]
    suffix = " ..." if len(encoded) > 32 else ""
    final_ratio = (raw_bytes_len / len(encoded)) if encoded else 1.0

    lines.extend([
        "-" * 78,
        f"Encoded tokens ({len(encoded)} total, {final_ratio:.2f}x compression):",
        " | ".join(rendered_tokens) + suffix,
    ])
    return "\n".join(lines)
