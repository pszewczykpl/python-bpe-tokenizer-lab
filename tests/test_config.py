import tempfile
import unittest
from pathlib import Path

from bpe_lab.config import TokenizerConfig, load_config


class ConfigTests(unittest.TestCase):
    def test_load_sample_toml(self) -> None:
        cfg = load_config(Path("samples/bpe.toml"))
        self.assertEqual(cfg.vocab_size, 360)
        self.assertEqual(cfg.min_pair_frequency, 2)
        self.assertEqual(cfg.special_tokens, ("<|bos|>", "<|eos|>", "<|pad|>"))
        self.assertEqual(cfg.extra_metadata.get("author"), "Piotr Szewczyk")

    def test_invalid_vocab_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            TokenizerConfig(vocab_size=128)
