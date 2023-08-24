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

    def test_deterministic_training_and_merge_order(self) -> None:
        corpus = "abab cdcd abab efef cdcd abab" * 4
        t1 = BPETokenizer(TokenizerConfig(vocab_size=290))
        t2 = BPETokenizer(TokenizerConfig(vocab_size=290))
        h1 = t1.train(corpus)
        h2 = t2.train(corpus)

        self.assertEqual(t1.merges, t2.merges)
        self.assertEqual([(s.pair, s.new_token_id, s.frequency) for s in h1],
                         [(s.pair, s.new_token_id, s.frequency) for s in h2])

    def test_json_save_load_exact_parity(self) -> None:
        corpus = Path("samples/polish.txt").read_text(encoding="utf-8")
        tok = BPETokenizer(TokenizerConfig(vocab_size=310))
        tok.train(corpus)

        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.json"
            tok.save(model_path)
            restored = BPETokenizer.load(model_path)

        self.assertEqual(restored.merges, tok.merges)
        self.assertEqual(restored.special_tokens, tok.special_tokens)
        probe = "<|bos|>Zażółć gęślą jaźń w UTF-8<|eos|>"
        self.assertEqual(restored.encode(probe), tok.encode(probe))
        self.assertEqual(restored.decode(restored.encode(probe)), probe)


if __name__ == "__main__":
    unittest.main()
