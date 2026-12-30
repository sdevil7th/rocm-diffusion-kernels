import unittest

from benchmarks.sweep import OPTIONS, distinct, pick
from rocm_diffusion_kernels import LaunchConfig


class LaunchTests(unittest.TestCase):
    def test_unsafe_launch(self):
        for kw in (
            dict(fetch=3),
            dict(threads=0),
            dict(vector=12),
            dict(inline_stats=1),
            dict(vector="8"),
            dict(fetch=True),
        ):
            with self.assertRaises(ValueError):
                LaunchConfig(**kw)

    def test_no_duplicate_control(self):
        for wave, duplicate in [(32, 2), (64, 3)]:
            planned = dict(distinct(OPTIONS, wave))
            self.assertEqual(len(planned), len(OPTIONS) - 1)
            self.assertNotIn(duplicate, planned)
            self.assertEqual(planned[0], LaunchConfig())

    def test_paired_order(self):
        self.assertEqual(pick([{"0": [1], "1": [0.5]}, {"0": [1], "1": [1.01]}]), "0")
        self.assertEqual(pick([{"0": [1], "1": [0.5]}, {"0": [1]}]), "0")
        self.assertEqual(pick([{"0": [1], "1": [0.5]}, {"0": [1], "1": [0.98]}]), "1")
        with self.assertRaises(ValueError):
            pick([{"0": [1]}, {}])

    def test_control_and_candidates(self):
        self.assertEqual(OPTIONS[0], LaunchConfig())
        self.assertEqual(len(OPTIONS), len(set(OPTIONS)))
        self.assertTrue(any(c.inline_stats for c in OPTIONS))
