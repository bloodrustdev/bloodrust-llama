import unittest
from compare_logits import compare


class LogitComparison(unittest.TestCase):
    def test_exact_and_mismatch(self):
        self.assertTrue(compare([1.0, -2.0], [1.0, -2.0], 0)['passed'])
        result = compare([1.0, -2.2], [1.0, -2.0], 0.05)
        self.assertFalse(result['passed'])
        self.assertEqual(result['worst_index'], 1)

    def test_invalid_vectors_fail_closed(self):
        for actual, expected in [([], []), ([1], [1, 2]), ([float('nan')], [0]),
                                 ([float('inf')], [float('inf')])]:
            with self.assertRaises(ValueError):
                compare(actual, expected, 0.05)


if __name__ == '__main__':
    unittest.main()
