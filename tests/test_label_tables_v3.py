import json
import logging
import tempfile
import unittest
from pathlib import Path

# Valid-looking Bitcoin addresses (format only).
A = ["1" + c * 30 for c in "ABCDEFGHJKLMNPQRSTUV"]


def _write(root):
    wyb = root / "wyb" / "bitcoinabuse"
    wyb.mkdir(parents=True)
    (wyb / "x.tags").write_text("\n".join([
        f"{A[0]},btc,miscabuse,,bitcoinabuse_sextortion,https://x",
        f"{A[1]},btc,miscabuse,,bitcoinabuse_other,https://x",            # dropped
        f"{A[2]},btc,serverransomware,deadbolt,ransomnote,https://x",
        f"{A[3]},btc,exchange,binance,,https://x",                       # white
        f"{A[4]},btc,gambling,betco.in,hacked-txin,https://x",           # dropped (hack)
        f"{A[5]},btc,lightningnetwork,open-channel,,https://x",          # white
        f"{A[6]},btc,usgov,fbi,silkroadseizure,https://x",               # dropped
        f"{A[7]},btc,exchange,kraken,,https://x",                        # also an anomaly below: ambiguous
        f"{A[8]},ltc,clipper,host_py,,https://x",                        # other chain
    ]))
    gs = root / "gs"
    gs.mkdir()
    (gs / "sextortion_talos.yaml").write_text(
        f"title: T\ncurrency: BTC\nabuse: sextortion\ntags:\n- address: {A[9]}\n- address: {A[7]}\n")
    (gs / "walletexplorer.yaml").write_text(
        "title: W\ncurrency: BTC\ntags:\n"
        f"- address: {A[10]}\n  label: Huobi.com\n  category: exchange\n  actor: huobi\n"
        f"- address: {A[11]}\n  label: HelixMixer\n  category: mixing_service\n"
        f"- address: {A[12]}\n  label: CrimeNetwork.cc\n  category: service\n")   # dubious: neither
    (gs / "exchange-wallets-bitmex_0.yaml").write_text(
        "title: B\ncategory: exchange\ncurrency: BTC\nactor: bitmex\ntags:\n"
        + "".join(f"- address: {address}\n" for address in A[13:17]))
    (gs / "samourai.yaml").write_text(f"title: S\ncurrency: BTC\ntags:\n- address: {A[17]}\n")  # not used
    (root / "BB.tsv").write_text("address\tlabel\ttransaction_number\tfirst_time\n"
                                 f"{A[18]}\tbenign\t5\t2021/1/1 0:00\n{A[19]}\tbenign\t0\t2021/1/1 0:00\n")


class LabelTablesV3Tests(unittest.TestCase):
    def test_sources_dedupe_ambiguity_and_caps(self):
        from index.external_labels import build_label_tables_v3

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write(root)
            anomalies, whites = build_label_tables_v3(
                {"watchyourback_dir": str(root / "wyb"), "graphsense_dir": str(root / "gs"),
                 "realcats_benign_tsv": str(root / "BB.tsv")},
                known_labels={A[2]: "montrealDeadbolt"}, white_addresses={A[10]}, anomaly_output=root / "a.json",
                white_output=root / "w.json", logger=logging.getLogger("t"), entity_cap=2)
            stored = json.loads((root / "w.json").read_text())

        self.assertEqual({a: r["label"] for a, r in anomalies.items()},
                         {A[0]: "wybSextortionScam", A[9]: "graphsenseSextortionScam",
                          A[11]: "graphsenseBitcoinTumbler"})
        self.assertNotIn(A[7], anomalies)   # named white elsewhere
        self.assertNotIn(A[7], whites)
        self.assertNotIn(A[10], whites)     # already a white sample
        self.assertNotIn(A[12], whites)     # dubious service
        self.assertNotIn(A[17], whites)
        self.assertTrue({A[3], A[5], A[18]} <= set(whites))
        self.assertNotIn(A[19], whites)     # no transactions
        self.assertEqual(sum(1 for r in whites.values() if r["entity"] == "bitmex"), 2)
        self.assertEqual(stored["capped"]["exchange:bitmex"], {"available": 4, "kept": 2})
        self.assertTrue(all(r["label"] == "white" for r in whites.values()))

    def test_categories_of_new_labels(self):
        from evaluation.families import category_of, family_of

        self.assertEqual(family_of("wybSextortionScam"), "SextortionScam")
        self.assertEqual(category_of("wybSextortionScam"), "extortion")
        self.assertEqual(category_of("wybClipper"), "theft")
        self.assertEqual(category_of("wybDeadbolt"), "ransomware")
        self.assertEqual(category_of("graphsenseLazarus"), "theft")
        self.assertEqual(category_of("graphsenseHydraMarket"), "illicit_service")
        self.assertEqual(category_of("graphsense7ev3n"), "ransomware")


if __name__ == "__main__":
    unittest.main()
