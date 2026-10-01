import json
import os
import tempfile
import unittest
from unittest import mock

from portfolio.provenance import (
    build_binary_consistency_errors,
    collect_build_provenance,
    sha256_file,
)


class ProvenanceTests(unittest.TestCase):
    def test_sha256_file_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "payload.bin")
            with open(path, "wb") as handle:
                handle.write(b"full5")
            first = sha256_file(path)
            second = sha256_file(path)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)

    def test_collect_build_provenance_loads_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "build_metadata.json")
            payload = {"schema_version": 1, "cuda_arch": "89"}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            with mock.patch.dict(
                os.environ,
                {"CUOSQP_BUILD_METADATA": path},
                clear=False,
            ):
                result = collect_build_provenance()
        self.assertEqual(result["metadata"], payload)
        self.assertEqual(len(result["metadata_sha256"]), 64)

    def test_binary_hash_must_match_build_metadata(self):
        build = {
            "metadata": {
                "binaries": {
                    "full5_gpu_solver_single": {"sha256": "a"},
                    "full5_gpu_solver_double": {"sha256": "b"},
                }
            },
            "binaries": {
                "full5_gpu_solver_single": {"sha256": "a"},
                "full5_gpu_solver_double": {"sha256": "different"},
            },
        }
        errors = build_binary_consistency_errors(build)
        self.assertEqual(
            errors,
            [
                "binary hash differs from build metadata: "
                "full5_gpu_solver_double"
            ],
        )


if __name__ == "__main__":
    unittest.main()
