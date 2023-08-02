import tempfile
import unittest
from pathlib import Path

from bpe_lab.config import TokenizerConfig
from bpe_lab.tokenizer import BPETokenizer


class TokenizerTests(unittest.TestCase):
    def test_round_trip_ascii_polish_emoji_and_code(self) -> None:
        corpus = (
            "Zażółć gęślą jaźń! Zażółć gęślą jaźń!\n"
            "def add(a: int, b: int) -> int: return a + b\n"
            "Status: OK 🚀✨ 100% deterministic.\n"
        )
        tok = BPETokenizer(TokenizerConfig(vocab_size=320))
        tok.train(corpus * 3)

        samples = [
            "",
            "Hello, world!",
            "Zażółć gęślą jaźń — ąćęłńóśźż ĄĆĘŁŃÓŚŹŻ",
            "Emoji test: 🚀🔥✅ and tabs\t+\nnewlines",
            "const fn = (x: number): number => x * 2;",
            "<|bos|>Zażółć gęślą jaźń<|eos|>",
        ]
        for text in samples:
            ids = tok.encode(text)
            self.assertEqual(tok.decode(ids), text)

    def test_skip_special_tokens_on_decode_and_unknown_id_error(self) -> None:
        tok = BPETokenizer(TokenizerConfig(vocab_size=280))
        tok.train("hello world hello world")
        ids = tok.encode("<|bos|>hello<|eos|>")
        self.assertEqual(tok.decode(ids, skip_special=True), "hello")
        with self.assertRaises(KeyError):
            tok.decode([99999])
