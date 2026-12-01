"""Check the actual published evidence used by the paper."""
import hashlib
import json
from pathlib import Path

import numpy as np

from portfolio.solvers.full5_problem import build_full5, max_violation
from portfolio.methods.portfolio_metrics import holdings_metrics
from scripts.formal_report_values import (
    expected_formal_macros, load_comparison_rows, main as formal_values_main, parse_formal_macros,
    validate_formal_macros,
)

ROOT = Path(__file__).resolve().parents[1]


def test_paper_values_match_published_main_comparison(tmp_path):
    comparison = ROOT / 'results/formal/8923fc5/main_8923fc5/portfolio/full5_comparison.csv'
    expected = expected_formal_macros(load_comparison_rows(comparison))
    output = tmp_path / 'formal_values.tex'
    arguments = ['--comparison', str(comparison), '--macros-out', str(output)]
    assert formal_values_main(arguments) == 0
    assert formal_values_main([*arguments, '--check']) == 0
    actual = parse_formal_macros(output.read_text(encoding='utf-8'))
    assert validate_formal_macros(actual, expected) == []


def test_published_results_match_their_checksums():
    manifest = json.loads((ROOT / 'results/formal/8923fc5/source_manifest.json').read_text())
    assert manifest['files']
    for relative, record in manifest['files'].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == record['published_sha256']


def test_five_asset_holdings_match_original_matrices():
    case = json.loads((ROOT / "results/paper_benchmarks/five_asset.json").read_text())
    inputs = case["inputs"]
    problem = build_full5(**inputs)
    n = inputs["n_assets"]
    i, j = np.triu_indices(n, k=1)
    for result in case["methods"].values():
        x = np.asarray(result["primal"])
        weights = x[:n]
        np.testing.assert_array_equal(result["weights"], weights)
        qp_objective = 0.5 * x @ (problem["P"] @ x) + problem["q"] @ x
        direct_objective = (np.sum(problem["risk_matrices"][:, 0, 0] * weights**2)
                            - np.dot(inputs["alpha"], weights)
                            + inputs["kappa_dev"] * np.abs(weights - 1 / n).sum()
                            + inputs["kappa_pair"] * np.abs(weights[i] - weights[j]).sum())
        violation = max_violation(x, problem["A"], problem["l"], problem["u"])
        np.testing.assert_allclose([qp_objective, direct_objective, violation, weights.sum()],
                                   [result["objective"], result["holdings_objective"],
                                    result["violation"], result["weight_sum"]], rtol=0, atol=1e-12)


def test_original_budget_error_is_independent_of_returned_slacks():
    case = json.loads((ROOT / "results/paper_benchmarks/five_asset.json").read_text())
    problem = build_full5(**case["inputs"])
    x = np.asarray(case["methods"]["GPU64"]["primal"])
    measured = holdings_metrics(problem, x)
    expected = np.abs(x[:5] - 0.2).sum() - 0.24
    np.testing.assert_allclose(measured["original_violation"], expected, rtol=0, atol=1e-12)
    assert measured["original_violation"] > 10 * measured["qp_violation"]
    different_slacks = x.copy()
    different_slacks[5:] = 1.0
    recalculated = holdings_metrics(problem, different_slacks)
    assert recalculated["original_violation"] == measured["original_violation"]
    assert recalculated["holdings_objective"] == measured["holdings_objective"]


def test_multiperiod_holdings_metrics_match_canonical_decomposition():
    from portfolio.solvers.full5_problem import original_objective

    coefficient = np.arange(1., 10.).reshape(3, 3)
    problem = build_full5(3, N=3, kappa_dev=coefficient,
                          kappa_pair=coefficient / 10,
                          a4=coefficient / 3, a4pair=coefficient / 4,
                          a5=coefficient / 5, a5pair=coefficient / 6,
                          downside_budget=0.001, path_budget=0.01,
                          pair_budget=0.01, global_budget=(2.9, 3.1))
    weights = np.array([[.34, .32, .33], [.33, .35, .32], [.33, .33, .35]])
    i, j = np.triu_indices(3, 1)
    deviation = weights - 1 / 3
    pairs = weights[i] - weights[j]
    x = np.concatenate([weights.T.ravel(), np.maximum(deviation, 0).T.ravel(),
                        np.maximum(-deviation, 0).T.ravel(), np.maximum(pairs, 0).T.ravel(),
                        np.maximum(-pairs, 0).T.ravel()])
    measured = holdings_metrics(problem, x)
    np.testing.assert_allclose(measured["holdings_objective"], original_objective(problem, x),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(measured["original_violation"],
                               max_violation(x, problem["A"], problem["l"], problem["u"]),
                               rtol=0, atol=1e-12)
