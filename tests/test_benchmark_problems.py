"""Check lifted regression/classification objectives against their original losses."""
import numpy as np
import pytest

from portfolio.benchmarks.benchmark_problems import make_problem


@pytest.mark.parametrize("family", ["Huber", "Lasso", "SVM"])
def test_lifted_objective_and_bounds_match_original_loss(family):
    features, samples = 4, 400
    problem = make_problem(family, features, seed=13)
    theta = np.array([.2, -.7, .5, -.1])
    design = problem["A"][:samples, :features]
    if family == "Huber":
        residual = design @ theta - problem["l"][:samples]
        quadratic = np.clip(residual, -1, 1)
        positive = np.maximum(residual - 1, 0)
        negative = np.maximum(-residual - 1, 0)
        x = np.r_[theta, quadratic, positive, negative]
        expected = np.where(abs(residual) <= 1, .5*residual**2, abs(residual)-.5).sum()
    elif family == "Lasso":
        residual = design @ theta - problem["l"][:samples]
        penalty = problem["q"][-1]
        x = np.r_[theta, residual, abs(theta)]
        expected = residual @ residual + penalty*abs(theta).sum()
    else:
        hinge = np.maximum(1 + design @ theta, 0)
        x = np.r_[theta, hinge]
        expected = .5*(theta @ theta + hinge.sum())
    actual = .5*x @ (problem["P"] @ x) + problem["q"] @ x
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12)
    values = problem["A"] @ x
    assert np.all(values >= problem["l"] - 1e-12)
    assert np.all(values <= problem["u"] + 1e-12)
