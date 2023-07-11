import unittest

from bpe_lab.config import TokenizerConfig
from bpe_lab.tokenizer import BPETokenizer
from bpe_lab.visualizer import format_token_bytes, render_merge_trace


class VisualizerTests(unittest.TestCase):
    def test_format_token_bytes_utf8_and_invalid_hex(self) -> None:
        self.assertEqual(format_token_bytes("ąć".encode("utf-8")), "'ąć'")
        self.assertEqual(format_token_bytes(b"\n"), "'\\n'")
        self.assertEqual(format_token_bytes(b"\xff\xfe"), "0xfffe")

    def test_render_merge_trace_contains_table_and_ratio(self) -> None:
        text = "banana bandana banana bandana " * 4
        tok = BPETokenizer(TokenizerConfig(vocab_size=275))
        tok.train(text)
        rendered = render_merge_trace(tok, text, max_steps=5)
        self.assertIn("BPE Merge Trace", rendered)
        self.assertIn("Encoded tokens", rendered)
        self.assertIn("compression", rendered)


if __name__ == "__main__":
    unittest.main()
