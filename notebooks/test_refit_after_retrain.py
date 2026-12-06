"""Tests for refit_after_retrain.py. Run from the repository root:

    python -m unittest discover -s notebooks -p "test_refit_after_retrain.py"
"""

import unittest

import pandas as pd

import contract_level_eval as E
import refit_after_retrain as F


class RefitTests(unittest.TestCase):
    def test_cutoff_file_matches_the_saved_tune_probabilities(self):
        """The committed cut-offs are exactly what the decided rules give on the committed probabilities."""
        new = F.refit().set_index("category")
        table = pd.read_csv(E.THRESHOLDS).set_index("category")
        for col in (F.CHUNK, F.ROUND1, F.FINAL):
            self.assertLess((new[col] - table.loc[new.index, col]).abs().max(), 1e-6, col)


if __name__ == "__main__":
    unittest.main()
