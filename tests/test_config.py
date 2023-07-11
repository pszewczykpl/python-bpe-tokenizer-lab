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

    def test_duplicate_special_tokens_raise(self) -> None:
        with self.assertRaises(ValueError):
            TokenizerConfig(special_tokens=("<|bos|>", "<|bos|>"))

    def test_invalid_toml_special_tokens_type_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.toml"
            path.write_text('[tokenizer]\nspecial_tokens = "not-a-list"\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
