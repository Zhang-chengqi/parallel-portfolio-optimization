import unittest

from scripts.import_formal_run import destination_for


class ImportFormalRunTests(unittest.TestCase):
    def test_destination_uses_single_run_component(self):
        destination = destination_for("results/formal", "persistent_run")
        self.assertEqual(destination.name, "persistent_run")
        self.assertEqual(destination.parent.name, "formal")

    def test_destination_rejects_nested_run_id(self):
        with self.assertRaisesRegex(ValueError, "single path component"):
            destination_for("results/formal", "../persistent_run")


if __name__ == "__main__":
    unittest.main()
