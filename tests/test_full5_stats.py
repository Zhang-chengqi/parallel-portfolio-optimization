from portfolio.benchmarks.full5_stats import summarize_times


def test_summarize_times_uses_sample_std_for_ci_inputs():
    mean, std = summarize_times([1.0, 3.0, 5.0])

    assert mean == 3.0
    assert std == 2.0
