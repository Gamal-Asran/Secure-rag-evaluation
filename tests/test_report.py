import unittest

from secure_rag.report import wilson


class WilsonTests(unittest.TestCase):
    def test_zero_successes_still_have_an_upper_bound(self):
        low, high = wilson(0, 50)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.071, places=3)

    def test_interval_contains_the_observed_share(self):
        low, high = wilson(5, 10)
        self.assertAlmostEqual(low, 0.237, places=3)
        self.assertAlmostEqual(high, 0.763, places=3)
        self.assertIsNone(wilson(0, 0))


if __name__ == "__main__":
    unittest.main()
