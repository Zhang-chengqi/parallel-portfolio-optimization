import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from portfolio.benchmarks.full5_reference import mosek_solve
from portfolio.methods.row_groups import full5_row_groups
from portfolio.solvers.full5_problem import build_full5


class FakeTask:
    instances = []

    def __init__(self, *, solsta="optimal"):
        self.solsta = solsta
        self.varbounds = {}
        self.conbounds = {}
        self.aijlist = None
        self.qobj = None
        self.x = None
        self.__class__.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def putintparam(self, key, value):
        self.log_param = (key, value)

    def appendvars(self, count):
        self.var_count = count

    def putvarbound(self, index, key, lower, upper):
        self.varbounds[index] = (key, lower, upper)

    def appendcons(self, count):
        self.con_count = count

    def putaijlist(self, rows, cols, values):
        self.aijlist = (list(rows), list(cols), list(values))

    def putconbound(self, index, key, lower, upper):
        self.conbounds[index] = (key, lower, upper)

    def putobjsense(self, sense):
        self.objsense = sense

    def putclist(self, indexes, values):
        self.clist = (list(indexes), list(values))

    def putqobj(self, rows, cols, values):
        self.qobj = (list(rows), list(cols), list(values))

    def optimize(self):
        self.optimized = True

    def getsolsta(self, solution_type):
        return {"optimal": "optimal", "not_optimal": "not_optimal"}[
            self.solsta
        ]

    def getxx(self, solution_type, output):
        output[:] = self.x


def fake_mosek_module(solsta="optimal"):
    module = SimpleNamespace()
    module.Task = lambda: FakeTask(solsta=solsta)
    module.iparam = SimpleNamespace(log="log")
    module.boundkey = SimpleNamespace(fr="fr", lo="lo", up="up", ra="ra")
    module.objsense = SimpleNamespace(minimize="minimize")
    module.soltype = SimpleNamespace(itr="itr")
    module.solsta = SimpleNamespace(optimal="optimal", not_optimal="not_optimal")
    return module


class MosekReferenceTests(unittest.TestCase):
    def setUp(self):
        FakeTask.instances.clear()
        self.prob = build_full5(3, N=2, global_budget=(0.0, 0.8))

    def _run(self, solsta="optimal"):
        module = fake_mosek_module(solsta)
        with mock.patch.dict(sys.modules, {"mosek": module}):
            return mosek_solve(self.prob), FakeTask.instances[-1]

    def test_problem_data_is_submitted_once_with_lower_triangle_q(self):
        result, task = self._run()
        self.assertEqual(result["status"], "optimal")
        self.assertTrue(task.optimized)

        Ac = self.prob["A"].tocoo()
        self.assertEqual(task.aijlist[0], Ac.row.astype(int).tolist())
        self.assertEqual(task.aijlist[1], Ac.col.astype(int).tolist())
        np.testing.assert_allclose(task.aijlist[2], Ac.data)

        Pc = self.prob["P"].tocoo()
        mask = Pc.row >= Pc.col
        self.assertEqual(task.qobj[0], Pc.row[mask].astype(int).tolist())
        self.assertEqual(task.qobj[1], Pc.col[mask].astype(int).tolist())
        np.testing.assert_allclose(task.qobj[2], Pc.data[mask])
        self.assertEqual(len(task.qobj[0]), int(np.count_nonzero(mask)))

    def test_bounds_map_infinite_values_and_keep_auxiliary_rows(self):
        _, task = self._run()
        self.assertEqual(len(task.varbounds), self.prob["n"])
        self.assertTrue(
            all(bound[0] == "fr" for bound in task.varbounds.values())
        )

        groups = full5_row_groups(self.prob)
        for index in range(groups.nonnegative.start, groups.nonnegative.stop):
            self.assertEqual(task.conbounds[index][0], "lo")
            self.assertEqual(task.conbounds[index][1], 0.0)
            self.assertEqual(task.conbounds[index][2], 1.0)

        for index, (lower, upper) in enumerate(
            zip(self.prob["l"], self.prob["u"])
        ):
            key = task.conbounds[index][0]
            if lower <= -1e6 and upper >= 1e6:
                self.assertEqual(key, "fr")
            elif lower <= -1e6:
                self.assertEqual(key, "up")
            elif upper >= 1e6:
                self.assertEqual(key, "lo")
            else:
                self.assertEqual(key, "ra")

    def test_nonoptimal_solution_returns_no_vector(self):
        result, task = self._run(solsta="not_optimal")
        self.assertEqual(result["status"], "not_optimal")
        self.assertIsNone(result["x"])
        self.assertFalse(hasattr(task, "optimized") and task.x is not None)

    def test_success_returns_solver_vector(self):
        module = fake_mosek_module("optimal")

        class SolutionTask(FakeTask):
            def getxx(self, solution_type, output):
                output[:] = self.prob_x

        task = SolutionTask(solsta="optimal")
        task.prob_x = self.prob["x0"]
        module.Task = lambda: task
        with mock.patch.dict(sys.modules, {"mosek": module}):
            result = mosek_solve(self.prob)

        np.testing.assert_allclose(result["x"], self.prob["x0"])


if __name__ == "__main__":
    unittest.main()
