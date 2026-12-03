import importlib.util, json, math, struct, tempfile, unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "compare", Path(__file__).with_name("compare_logits.py")
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
THRESHOLDS = json.loads(Path(__file__).with_name("thresholds.json").read_text())


class TestNumericalGate(unittest.TestCase):
    def test_identical_full_logits_pass_and_zero_kl(self):
        metric = m.Metric()
        metric.row([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], 127, 2)
        r = metric.result(THRESHOLDS["cross_runtime"])
        self.assertTrue(r["passed"])
        self.assertEqual(r["mean_kl_baseline_to_candidate"], 0)
        self.assertEqual(r["normalized_rmse_logit"], 0)

    def test_large_common_shift_rejected_even_when_probabilities_same(self):
        metric = m.Metric()
        metric.row([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], 127, 2)
        r = metric.result(THRESHOLDS["cross_runtime"])
        self.assertFalse(r["passed"])
        self.assertIn("max_abs_logit", r["failed_checks"])
        self.assertAlmostEqual(r["mean_nll_delta"], 0)

    def test_greedy_flip_rejected(self):
        metric = m.Metric()
        metric.row([1.0, 1.00001], [1.00001, 1.0], 127, 0)
        r = metric.result(THRESHOLDS["cross_runtime"])
        self.assertFalse(r["passed"])
        self.assertIn("top1_mismatches", r["failed_checks"])

    def test_binary_reader_finite_and_position_and_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sample.bin"
            header = m.HEADER.pack(b"TLMCOR1\0", 2, 1, 2, 128, 2048)
            p.write_bytes(
                header
                + b"".join(
                    m.RECORD.pack(i, 127, 1) + struct.pack("<2f", 1, 2)
                    for i in range(2)
                )
            )
            dump = m.Dump(p)
            self.assertEqual(dump.row(1, 0)[0], (1, 127, 1))
            self.assertEqual(list(dump.row(0, 0)[1]), [1.0, 2.0])
            dump.close()
            p.write_bytes(p.read_bytes()[:-1])
            self.assertRaises(ValueError, m.Dump, p)
            p.write_bytes(
                header
                + b"".join(
                    m.RECORD.pack(i, 127, 1) + struct.pack("<2f", math.nan, 2)
                    for i in range(2)
                )
            )
            self.assertRaises(ValueError, m.Dump(p).row, 0, 0)

    def test_repeat_targets_checked(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"

            def write(path, second_target):
                path.write_bytes(
                    m.HEADER.pack(b"TLMCOR1\0", 2, 32, 2, 128, 2048)
                    + b"".join(
                        m.RECORD.pack(i, 127 + j, second_target if i else 0)
                        + struct.pack("<2f", 1, 2)
                        for i in range(2)
                        for j in range(32)
                    )
                )

            write(a, 0)
            write(b, 0)
            self.assertTrue(m.compare(a, b)["passed"])
            write(b, 1)
            self.assertRaises(ValueError, m.compare, a, b)


if __name__ == "__main__":
    unittest.main()
