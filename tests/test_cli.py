import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from bpe_lab.cli import main


class CliTests(unittest.TestCase):
    def test_train_encode_decode_cli_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "bpe.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([
                    "train",
                    "--input", "samples/english.txt",
                    "--output", str(model_path),
                    "--vocab-size", "300",
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(model_path.exists())

            enc_buf = io.StringIO()
            with redirect_stdout(enc_buf):
                rc = main(["encode", "--model", str(model_path), "--text", "Byte-Pair Encoding"])
            self.assertEqual(rc, 0)
            ids = json.loads(enc_buf.getvalue().strip())
            self.assertTrue(all(isinstance(i, int) for i in ids))

            dec_buf = io.StringIO()
            with redirect_stdout(dec_buf):
                rc = main(["decode", "--model", str(model_path), "--ids", ",".join(map(str, ids))])
            self.assertEqual(rc, 0)
            self.assertEqual(dec_buf.getvalue().strip(), "Byte-Pair Encoding")
