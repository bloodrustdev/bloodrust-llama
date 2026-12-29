import unittest
from metal_parity import oracle_ids


class OracleParsing(unittest.TestCase):
    def test_exact_ids_including_end_token(self):
        log = "n_gen = 1, n_remaining = 1, next token: 12095 ' Paris'\n"
        log += "n_gen = 2, n_remaining = 0, next token: 151645 '<|im_end|>'"
        self.assertEqual(oracle_ids(log, 2), [12095, 151645])

    def test_short_without_eog_fails(self):
        with self.assertRaises(ValueError):
            oracle_ids("n_gen = 1, n_remaining = 1, next token: 13", 2)

    def test_short_with_eog_passes(self):
        log = "printing all EOG tokens:\nI load:   - 151645 ('<|im_end|>')\n"
        log += "n_gen = 1, n_remaining = 1, next token: 151645"
        self.assertEqual(oracle_ids(log, 2), [151645])

    def test_missing_diagnostics_fail_closed(self):
        with self.assertRaises(ValueError):
            oracle_ids('Paris.', 2)

    def test_missing_middle_token_fails(self):
        with self.assertRaises(ValueError):
            oracle_ids('n_gen = 2, n_remaining = 0, next token: 13', 2)


if __name__ == '__main__':
    unittest.main()
