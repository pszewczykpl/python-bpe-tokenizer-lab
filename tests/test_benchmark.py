import unittest

from bpe_lab.benchmark import format_benchmark_table, load_sample_corpora, run_benchmarks
from bpe_lab.config import TokenizerConfig


class BenchmarkTests(unittest.TestCase):
    def test_sample_corpora_benchmarks_pass_round_trip(self) -> None:
        corpora = load_sample_corpora("samples")
        self.assertEqual(set(corpora.keys()), {"polish", "english", "code"})
        results = run_benchmarks(corpora, TokenizerConfig(vocab_size=340))
        self.assertEqual(len(results), 3)
        for metric in results:
            self.assertTrue(metric.round_trip_ok, f"round-trip failed for {metric.name}")
            self.assertGreater(metric.compression_ratio, 1.0)

        table = format_benchmark_table(results)
        self.assertIn("polish", table)
        self.assertIn("english", table)
        self.assertIn("code", table)


if __name__ == "__main__":
    unittest.main()
