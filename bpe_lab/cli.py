"""Command-line interface for training, inspecting, and benchmarking BPE tokenizers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from bpe_lab.benchmark import format_benchmark_table, load_sample_corpora, run_benchmarks
from bpe_lab.config import TokenizerConfig, load_config
from bpe_lab.tokenizer import BPETokenizer
from bpe_lab.visualizer import render_merge_trace


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bpe-lab",
        description="Educational Byte-Pair Encoding (BPE) tokenizer lab",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train a BPE tokenizer on a text file")
    p_train.add_argument("--input", required=True, help="Path to training corpus")
    p_train.add_argument("--output", required=True, help="Path to save JSON model")
    p_train.add_argument("--config", help="Optional TOML config file")
    p_train.add_argument("--vocab-size", type=int, help="Override target vocab size")

    p_encode = sub.add_parser("encode", help="Encode text using a saved JSON model")
    p_encode.add_argument("--model", required=True, help="Path to saved JSON model")
    p_encode.add_argument("--text", required=True, help="Input text to encode")

    p_decode = sub.add_parser("decode", help="Decode comma-separated token IDs")
    p_decode.add_argument("--model", required=True, help="Path to saved JSON model")
    p_decode.add_argument("--ids", required=True, help="Comma-separated token IDs")

    p_trace = sub.add_parser("trace", help="Train and print a step-by-step merge trace")
    p_trace.add_argument("--input", required=True, help="Path to corpus file")
    p_trace.add_argument("--vocab-size", type=int, default=300, help="Target vocab size")
    p_trace.add_argument("--steps", type=int, default=12, help="Max merge steps to display")

    p_bench = sub.add_parser("bench", help="Benchmark Polish, English, and code corpora")
    p_bench.add_argument("--samples-dir", default="samples", help="Directory containing sample corpora")
    p_bench.add_argument("--config", help="Optional TOML config file")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    match args.command:
        case "train":
            cfg = load_config(args.config) if args.config else TokenizerConfig()
            if args.vocab_size is not None:
                cfg = TokenizerConfig(
                    vocab_size=args.vocab_size,
                    min_pair_frequency=cfg.min_pair_frequency,
                    special_tokens=cfg.special_tokens,
                    split_pattern=cfg.split_pattern,
                )
            text = Path(args.input).read_text(encoding="utf-8")
            tok = BPETokenizer(config=cfg)
            steps = tok.train(text)
            tok.save(args.output)
            print(f"Trained {len(steps)} merges (vocab={tok.vocab_size}) -> {args.output}")
            return 0

        case "encode":
            tok = BPETokenizer.load(args.model)
            ids = tok.encode(args.text)
            print(json.dumps(ids))
            return 0

        case "decode":
            tok = BPETokenizer.load(args.model)
            ids = [int(part.strip()) for part in args.ids.split(",") if part.strip()]
            print(tok.decode(ids))
            return 0

        case "trace":
            text = Path(args.input).read_text(encoding="utf-8")
            tok = BPETokenizer(TokenizerConfig(vocab_size=args.vocab_size))
            tok.train(text)
            print(render_merge_trace(tok, text, max_steps=args.steps))
            return 0

        case "bench":
            cfg = load_config(args.config) if args.config else TokenizerConfig()
            corpora = load_sample_corpora(args.samples_dir)
            if not corpora:
                print(f"No sample corpora found in {args.samples_dir}", file=sys.stderr)
                return 1
            metrics = run_benchmarks(corpora, config=cfg)
            print(format_benchmark_table(metrics))
            return 0

        case _:
            parser.print_help()
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
