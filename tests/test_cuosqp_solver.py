import unittest
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import scipy.sparse as sp

from portfolio.solvers.cuosqp_solver import solve


class CuosqpSolverTests(unittest.TestCase):
    def test_eps_without_rho_sigma_is_serialized(self):
        def fake_run(command, **kwargs):
            data = Path(command[1]).read_bytes()
            header = struct.unpack_from("<6i", data)
            self.assertEqual(header[4], -1)
            rho, sigma, eps = struct.unpack_from("<3f", data, 24)
            self.assertAlmostEqual(rho, 0.1)
            self.assertAlmostEqual(sigma, 1e-4)
            self.assertAlmostEqual(eps, 1e-5)
            return SimpleNamespace(
                returncode=0,
                stdout=np.zeros(1, dtype=np.float32).tobytes()
                + b"\nsolved,1,0,0,0", stderr=b"",
            )

        with mock.patch("portfolio.solvers.cuosqp_solver._find_cli",
                        return_value="solver_cli"), mock.patch(
            "portfolio.solvers.cuosqp_solver.subprocess.run",
            side_effect=fake_run,
        ):
            solve(sp.eye(1, format="csc"), np.zeros(1),
                  sp.eye(1, format="csc"), np.zeros(1), np.ones(1), eps=1e-5)

    def test_failed_serialization_does_not_leave_problem_file(self):
        with tempfile.TemporaryDirectory() as directory:
            original = tempfile.NamedTemporaryFile

            def make_temp(**kwargs):
                return original(dir=directory, **kwargs)

            with mock.patch("portfolio.solvers.cuosqp_solver._find_cli",
                            return_value="solver_cli"), mock.patch(
                "portfolio.solvers.cuosqp_solver.tempfile.NamedTemporaryFile",
                side_effect=make_temp,
            ), self.assertRaises((TypeError, ValueError)):
                solve(sp.eye(1, format="csc"), np.asarray([object()]),
                      sp.eye(1, format="csc"), np.zeros(1), np.ones(1))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_each_call_uses_an_independent_problem_file(self):
        seen = []

        def fake_run(command, **kwargs):
            path = Path(command[1])
            self.assertTrue(path.is_file())
            seen.append(path)
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    np.zeros(1, dtype=np.float64).tobytes()
                    + b"\nsolved,1,0,0,0"
                ),
                stderr=b"",
            )

        P = sp.csc_matrix([[1.0]])
        A = sp.csc_matrix([[1.0]])
        with mock.patch(
            "portfolio.solvers.cuosqp_solver._find_cli",
            return_value="solver_cli",
        ), mock.patch(
            "portfolio.solvers.cuosqp_solver.subprocess.run",
            side_effect=fake_run,
        ):
            first = solve(
                P,
                np.asarray([0.0]),
                A,
                np.asarray([0.0]),
                np.asarray([1.0]),
                precision="double",
                return_x=True,
            )
            second = solve(
                P,
                np.asarray([0.0]),
                A,
                np.asarray([0.0]),
                np.asarray([1.0]),
                precision="double",
                return_x=True,
            )

        self.assertEqual(first["status"], "solved")
        self.assertEqual(second["status"], "solved")
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen[0], seen[1])
        self.assertFalse(seen[0].exists())
        self.assertFalse(seen[1].exists())


if __name__ == "__main__":
    unittest.main()
