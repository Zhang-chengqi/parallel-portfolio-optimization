import tempfile
import unittest
from pathlib import Path

from scripts.cluster_preflight import run_root_is_external


class ClusterPreflightTests(unittest.TestCase):
    def test_run_root_outside_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "project"
            root.mkdir()
            self.assertTrue(run_root_is_external(root, Path(tmp) / "runs"))
            self.assertFalse(run_root_is_external(root, root / "results"))


if __name__ == "__main__":
    unittest.main()
