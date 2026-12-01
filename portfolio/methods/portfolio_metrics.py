"""Evaluate the original five-constraint portfolio using its holdings."""
import numpy as np

from portfolio.methods.row_groups import full5_row_groups
from portfolio.methods.structured_pairwise import pairwise_negative_sums_weighted
from portfolio.solvers.full5_problem import max_violation


def holdings_metrics(problem, solution):
    """Recompute costs and budgets directly from the weight block.

    Auxiliary values returned by an unfinished solve can disagree with the
    holdings. The nonlinear terms here use the holdings and model coefficients.
    """
    x = np.asarray(solution, dtype=float)
    n, periods = problem["n_assets"], problem["N"]
    weights = x[:n * periods].reshape(periods, n).T
    i, j = np.triu_indices(n, k=1)
    reference_deviation = np.abs(weights - problem["v"][:, None])
    constraint_deviation = np.abs(weights - problem["u_ref"][:, None])
    pair_deviation = np.abs(weights[i] - weights[j])
    reward = float(np.sum(problem["alpha_values"] * weights))
    risk = float(problem["risk_gamma"] * np.einsum(
        "it,its,is->", weights, problem["risk_matrices"], weights))
    dev_cost = float(np.sum(problem["kappa_dev_values"] * reference_deviation))
    pair_cost = float(np.sum(problem["kappa_pair_values"] * pair_deviation))
    path_usage = np.sum(problem["a4_values"] * constraint_deviation, axis=0)
    pair_usage = np.sum(problem["a4pair_values"] * pair_deviation, axis=0)
    downside_usage = problem["a5_values"] * np.maximum(
        problem["u_ref"][:, None] - weights, 0.0)
    for period in range(periods):
        downside_usage[:, period] += pairwise_negative_sums_weighted(
            weights[:, period], problem["a5pair_values"][:, period])
    groups = full5_row_groups(problem)
    stop = groups.constraints_3.stop
    linear_values = problem["A"][:stop, :n * periods] @ weights.T.reshape(-1)
    violations = {
        "weight_and_return_bounds": float(max(
            0.0, (problem["l"][:stop] - linear_values).max(),
            (linear_values - problem["u"][:stop]).max())),
        "path_budget": float(max(0.0, (path_usage - problem["path_budget"]).max())),
        "pair_budget": float(max(0.0, (pair_usage - problem["pair_budget"]).max())),
        "downside_budget": float(max(0.0, (downside_usage - problem["downside_budget"]).max())),
    }
    if problem["global_budget"] is not None:
        low, high = problem["global_budget"]
        violations["total_weight"] = float(max(0.0, low - weights.sum(), weights.sum() - high))
    return dict(holdings_objective=-reward + risk + dev_cost + pair_cost,
                reward=reward, risk=risk, deviation_cost=dev_cost, pair_cost=pair_cost,
                original_violation=max(violations.values()), violations=violations,
                qp_violation=max_violation(x, problem["A"], problem["l"], problem["u"]),
                path_usage=path_usage.tolist(), pair_usage=pair_usage.tolist(),
                maximum_downside_usage=float(downside_usage.max()))
