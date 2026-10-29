import unittest

from portfolio.instances import load_instance_manifest, normalized_sha256


class InstanceManifestTests(unittest.TestCase):
    def test_source_data_hashes_match_checked_in_files(self):
        manifest = load_instance_manifest()

        self.assertEqual(
            normalized_sha256("portfolio/data/FF5_Monthly.csv"),
            "53585f1413618587a26066ffcf3ee73dc1478b0a6ce70c81ba41e767bd6db4be",
        )
        self.assertEqual(
            normalized_sha256("portfolio/data/ff1000_returns.csv"),
            "e9c7e07215b652795b49bdc5076b9b10b80ecdf75c2dadcb96ed7d87278f1630",
        )
        self.assertEqual(
            manifest["source_data"]["ff5"]["sha256_normalized"],
            normalized_sha256("portfolio/data/FF5_Monthly.csv"),
        )
        self.assertEqual(
            manifest["source_data"]["generated_returns"]["sha256_normalized"],
            normalized_sha256("portfolio/data/ff1000_returns.csv"),
        )

    def test_required_instance_families_are_pinned(self):
        families = load_instance_manifest()["families"]

        self.assertEqual(
            {
                (point["n"], point["N"])
                for point in families["conformance_small"]["points"]
            },
            {
                (5, 1),
                (5, 3),
                (10, 1),
                (10, 3),
                (20, 1),
                (20, 3),
            },
        )
        self.assertEqual(
            families["main_ff5_n1000"]["points"],
            [{"n": 1000, "N": 1, "seed": 42}],
        )
        self.assertEqual(
            families["main_ff5_n1000"]["global_budget_high"],
            0.80,
        )
        self.assertEqual(
            families["main_ff5_n1000"]["downside_budget"],
            0.000201,
        )
        self.assertEqual(
            families["multiperiod_n100"]["global_budget_high"],
            {"1": 0.90, "3": 2.70},
        )
        self.assertEqual(families["binding_n20"]["ns"], [20])
        self.assertEqual(families["binding_n20"]["periods"], [1, 3])
        self.assertEqual(
            families["risk_sensitivity_n20_n100"]["points"],
            [
                {"n": 20, "N": 3, "seed": 920},
                {"n": 100, "N": 3, "seed": 1000},
            ],
        )


if __name__ == "__main__":
    unittest.main()
