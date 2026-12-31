import unittest
from pricing import apply_discount


class TestPricing(unittest.TestCase):
    def test_apply_discount_25_percent(self):
        self.assertEqual(apply_discount(200, 25), 150)

    def test_invalid_pct_raises(self):
        with self.assertRaises(ValueError):
            apply_discount(200, -5)

    def test_zero_percent_discount(self):
        self.assertEqual(apply_discount(200, 0), 200)


if __name__ == "__main__":
    unittest.main()
