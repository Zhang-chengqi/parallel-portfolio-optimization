import json
import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from portfolio.provenance import (
    build_binary_consistency_errors,
    collect_build_provenance,
    sha256_file,
)
from scripts.verify_run import verify_run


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
                    "solver_cli_gpu": {"sha256": "s"},
                    "solver_cli_double": {"sha256": "t"},
                    "full5_gpu_solver_single": {"sha256": "a"},
                    "full5_gpu_solver_double": {"sha256": "b"},
                }
            },
            "binaries": {
                "solver_cli_gpu": {"sha256": "s"},
                "solver_cli_double": {"sha256": "t"},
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

    def test_formal_verifier_requires_solver_cli_provenance(self):
        labels = (
            "solver_cli_gpu",
            "solver_cli_double",
            "full5_gpu_solver_single",
            "full5_gpu_solver_double",
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            metadata_binaries = {
                label: {"sha256": label}
                for label in labels
                if label != "solver_cli_gpu"
            }
            manifest = {
                "manifest_schema_version": 2,
                "project_fingerprint": "a" * 64,
                "failed": False,
                "profile": "smoke",
                "environment": {
                    "cuda_toolkit": "release 12.2",
                    "mosek": "11.2.4",
                    "git_dirty": False,
                    "build": {
                        "metadata_sha256": "b" * 64,
                        "metadata": {
                            "selected_builds": ["gpu", "double"],
                            "cuda_arch": "89",
                            "cuda_compiler": "/usr/local/cuda/bin/nvcc",
                            "builds": {"gpu": {}, "double": {}},
                            "binaries": metadata_binaries,
                        },
                        "binaries": {
                            label: {"sha256": label}
                            for label in labels
                        },
                    },
                },
                "steps": [],
            }
            (run_dir / "manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            errors = verify_run(
                run_dir,
                [],
                check_source_fingerprint=False,
                require_build_provenance=True,
            )

        self.assertIn(
            "build metadata binary hash is missing: solver_cli_gpu",
            errors,
        )


if __name__ == "__main__":
    unittest.main()
