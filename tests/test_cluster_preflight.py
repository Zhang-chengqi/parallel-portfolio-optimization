import tempfile
import unittest
from pathlib import Path

from scripts.cluster_preflight import run_root_is_external
from scripts.cluster_preflight import (
    parse_os_release,
    run_root_is_writable,
)


class ClusterPreflightTests(unittest.TestCase):
    def test_run_root_outside_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            root.mkdir()
            self.assertTrue(run_root_is_external(root, Path(tmp) / "runs"))
            self.assertFalse(run_root_is_external(root, root / "results"))

    def test_parse_os_release(self):
        values = parse_os_release(
            'NAME="Ubuntu"\nVERSION_ID="20.04"\nID=ubuntu\n'
        )
        self.assertEqual(values["NAME"], "Ubuntu")
        self.assertEqual(values["VERSION_ID"], "20.04")
        self.assertEqual(values["ID"], "ubuntu")

    def test_run_root_write_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(run_root_is_writable(Path(tmp) / "runs"))


if __name__ == "__main__":
    unittest.main()
