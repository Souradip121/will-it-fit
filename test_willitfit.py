import contextlib
import io
import unittest
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import willitfit
from willitfit import GIB, Model

# An 8B model with grouped key/value heads, at 4.5 bits per weight.
SAMPLE_MODEL = Model(
    params_billions=Fraction(8),
    bits_per_weight=Fraction("4.5"),
    layers=32,
    kv_heads=8,
    head_dim=128,
)

SAMPLE_OPTIONS = {
    "--params": "8", "--bits": "4.5", "--context": "8192", "--layers": "32",
    "--hidden": "4096", "--heads": "32", "--kv-heads": "8", "--memory": "8",
}

SAMPLE_OUTPUT = """\
Weights         4.19 GiB
KV cache        1.00 GiB  (8192 tokens at 128.0 KiB each)
Overhead        0.50 GiB
Total           5.69 GiB
Memory          8.00 GiB  (71.1% used)

Fits: yes
Largest context that fits: 27107 tokens
Largest context for a yes: 20554 tokens
"""


def run(changes=None):
    """Run the tool with the sample options; a None value drops an option."""
    options = {**SAMPLE_OPTIONS, **(changes or {})}
    argv = []
    for name, value in options.items():
        if value is not None:
            argv += [name, value]
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = willitfit.main(argv)
        except SystemExit as stop:
            code = stop.code
    return code, out.getvalue(), err.getvalue()


class FormulaTests(unittest.TestCase):
    def test_weights_are_params_times_bits_over_eight(self):
        self.assertEqual(SAMPLE_MODEL.weights_bytes(), 4_500_000_000)

    def test_kv_cache_bytes_per_token(self):
        self.assertEqual(SAMPLE_MODEL.kv_bytes_per_token(), 131072)

    def test_kv_cache_scales_with_kv_bits(self):
        model = replace(SAMPLE_MODEL, kv_bits=Fraction(8))
        self.assertEqual(model.kv_bytes_per_token(), 65536)

    def test_total_adds_weights_cache_and_overhead(self):
        expected = 4_500_000_000 + GIB + GIB // 2
        self.assertEqual(SAMPLE_MODEL.total_bytes(8192), expected)

    def test_verdict_limits(self):
        cases = [(90, "yes"), (91, "tight"), (100, "tight"), (101, "no")]
        for total, expected in cases:
            with self.subTest(total=total):
                self.assertEqual(willitfit.verdict(total, 100), expected)

    def test_one_token_over_the_largest_context_does_not_fit(self):
        memory = 8 * GIB
        largest = SAMPLE_MODEL.max_context(memory)
        self.assertEqual(largest, 27107)
        self.assertLessEqual(SAMPLE_MODEL.total_bytes(largest), memory)
        self.assertGreater(SAMPLE_MODEL.total_bytes(largest + 1), memory)

    def test_largest_context_is_zero_when_weights_do_not_fit(self):
        self.assertEqual(SAMPLE_MODEL.max_context(2 * GIB), 0)


class CommandLineTests(unittest.TestCase):
    def test_sample_output(self):
        code, out, _ = run()
        self.assertEqual(code, 0)
        self.assertEqual(out, SAMPLE_OUTPUT)

    def test_readme_shows_the_real_output(self):
        readme = Path(__file__).with_name("README.md")
        self.assertIn(SAMPLE_OUTPUT, readme.read_text(encoding="utf-8"))

    def test_model_that_does_not_fit_returns_one(self):
        code, out, _ = run({"--memory": "4"})
        self.assertEqual(code, 1)
        self.assertIn("Fits: no", out)
        self.assertIn("Largest context that fits: none", out)

    def test_kv_heads_default_to_heads(self):
        _, out, _ = run({"--kv-heads": None})
        self.assertIn("at 512.0 KiB each", out)

    def test_head_dim_overrides_hidden_size(self):
        _, out, _ = run({"--head-dim": "256"})
        self.assertIn("at 256.0 KiB each", out)

    def test_uneven_heads_need_head_dim(self):
        code, _, err = run({"--hidden": "4100"})
        self.assertEqual(code, 2)
        self.assertIn("--head-dim", err)

    def test_bad_values_are_rejected(self):
        cases = [("--params", "0"), ("--bits", "nan"), ("--memory", "inf"),
                 ("--overhead", "x"), ("--context", "1.5"),
                 ("--kv-heads", "64")]
        for name, value in cases:
            with self.subTest(option=name, value=value):
                code, out, err = run({name: value})
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn(name, err)


if __name__ == "__main__":
    unittest.main()
