import json
import tempfile
import unittest
from pathlib import Path

from utils.label_sources import read_extra_labels, read_ransomwhere
from utils.labels import binary_label


class RansomwhereTests(unittest.TestCase):
    def test_labels_families_and_skips_other_chains(self):
        rows = [
            {"address": "1Conti", "blockchain": "bitcoin", "family": "Conti", "transactions": []},
            {"address": "1Revil", "blockchain": "bitcoin", "family": "REvil / Sodinokibi"},
            {"address": "1NoFamily", "blockchain": "bitcoin", "family": ""},
            {"address": "0xEth", "blockchain": "ethereum", "family": "Other"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ransomwhere.json"
            path.write_text(json.dumps(rows))
            labels = read_ransomwhere(path)
            merged = read_extra_labels([{"path": str(path), "format": "ransomwhere", "prefix": "rw"}])

        self.assertEqual(labels, {"1Conti": "ransomwhereConti", "1Revil": "ransomwhereREvilSodinokibi",
                                  "1NoFamily": "ransomwhereUnlabeled"})
        self.assertEqual(merged["1Conti"], "rwConti")
        self.assertTrue(all(binary_label(label) == "anomaly" for label in labels.values()))

    def test_unknown_format_is_rejected(self):
        with self.assertRaises(ValueError):
            read_extra_labels([{"path": "x", "format": "csv-of-something"}])


if __name__ == "__main__":
    unittest.main()
