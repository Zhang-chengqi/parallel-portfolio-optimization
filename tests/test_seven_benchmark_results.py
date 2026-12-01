"""Validate the complete seven-family archive used by the report."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.plot_seven_benchmarks import summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "seven_benchmarks"


def test_all_1050_paired_inputs_and_105_summaries_are_archived():
    instances = pd.read_csv(RESULTS / "instances.csv")
    actual = summarize(instances)
    published = pd.read_csv(RESULTS / "summary.csv")
    assert len(actual) == len(published) == 105
    pd.testing.assert_frame_equal(actual[["family", "size"]], published[["family", "size"]])
    numeric = actual.select_dtypes(include="number").columns
    np.testing.assert_allclose(actual[numeric], published[numeric], equal_nan=True, rtol=1e-12, atol=1e-12)


def test_converged_records_have_finite_quality_and_nonnegative_timing():
    instances = pd.read_csv(RESULTS / "instances.csv")
    solved = instances[instances.status.eq("solved")]
    columns = ["objective", "violation", "setup_s", "solve_s", "solver_total_s"]
    assert np.isfinite(solved[columns].to_numpy()).all()
    assert (solved[["violation", "setup_s", "solve_s", "solver_total_s"]] >= 0).all().all()
    # The CLI rounds each millisecond field independently to three decimals.
    np.testing.assert_allclose(solved.setup_s + solved.solve_s, solved.solver_total_s,
                               rtol=1e-12, atol=1.5e-6)


def test_upstream_verification_uses_the_experiment_numeric_environment():
    verification = json.loads((RESULTS / "generator_validation.json").read_bytes())
    environment = json.loads((RESULTS / "environment.json").read_bytes())
    assert verification["numpy"] == environment["numpy"]
    assert verification["scipy"] == environment["scipy"]
    assert len(verification["records"]) == 14
    for row in verification["records"]:
        assert max(row["max_absolute_error"].values()) < 1e-10


def test_seven_archive_data_match_release_checksums():
    checked = 0
    for line in (RESULTS / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        # Source hashes identify the run; archived data remain immutable.
        if relative.startswith("../"):
            continue
        assert hashlib.sha256((RESULTS / relative).read_bytes()).hexdigest() == expected
        checked += 1
    assert checked >= 6


def test_relocated_calls_have_matching_process_memory_audits():
    audit = pd.read_csv(RESULTS / "timing_audit.csv")
    instances = pd.read_csv(RESULTS / "instances.csv")
    layout = json.loads((RESULTS / "execution_layout.json").read_bytes())
    keys = ["family", "size", "seed", "method"]
    assert not audit.duplicated(keys).any()
    assert len(audit) == layout["audited_calls"]
    assert len(audit) + layout["retained_before_relocation"] == len(instances)
    assert audit.merge(instances, on=keys).shape[0] == len(audit)
    retained = pd.concat([instances[instances.seed.isin(worker["seeds"])].iloc[
        :worker["retained_before_relocation"]] for worker in layout["workers"]])
    expected = set(map(tuple, instances[keys].to_numpy())) - set(map(tuple, retained[keys].to_numpy()))
    assert set(map(tuple, audit[keys].to_numpy())) == expected
    assert audit.swap_peak_kib.ge(0).all()
    observed = audit[audit.swap_peak_kib.gt(0)]
    documented = layout["paging_observations"]
    assert len(documented) == len(observed)
    for item in documented:
        matching = observed
        for key in keys:
            matching = matching[matching[key].eq(item[key])]
        assert len(matching) == 1
        assert int(matching.iloc[0].swap_peak_kib) == item["swap_peak_kib"]
        assert item["included_in_primary"]
    assert audit.wrapper_wall_s.ge(0).all()
    events = json.loads((RESULTS / "infrastructure_events.json").read_bytes())
    assert len(events) == layout["interrupted_attempts"]
    assert all(event["kind"] == "infrastructure_interrupted" for event in events)
    assert all(event["input_bytes_match"] for event in events)


def test_uniform_gpu_remeasurement_keeps_earlier_calls_and_identical_inputs():
    primary = pd.read_csv(RESULTS / "instances.csv")
    earlier = pd.read_csv(RESULTS / "shared_gpu_measurements.csv")
    failures = pd.read_csv(RESULTS / "initialization_failures.csv")
    admission = pd.read_csv(RESULTS / "gpu_admission.csv")
    layout = json.loads((RESULTS / "execution_layout.json").read_bytes())
    keys = ["family", "size", "seed", "method"]
    assert len(earlier) == layout["shared_gpu_remeasurements"]
    assert earlier.family.eq("Equality").all() and earlier.method.eq("GPU").all()
    assert len(failures) == layout["initialization_failures"]
    assert failures.status.eq("error").all()
    assert failures[["iter", "solver_total_s", "objective", "violation"]].isna().all().all()
    for previous in (earlier, failures):
        paired = previous.merge(primary, on=keys, suffixes=("_before", "_after"))
        assert len(paired) == len(previous)
        assert paired.problem_sha256_before.eq(paired.problem_sha256_after).all()
    assert not admission.duplicated(["family", "size", "seed"]).any()
    assert admission.free_mib.ge(8192).all() and admission.utilization_pct.le(20).all()
    equality_gpu = primary[primary.family.eq("Equality") & primary.method.eq("GPU")]
    assert len(equality_gpu.merge(admission, on=["family", "size", "seed"])) == 150
    audit = pd.read_csv(RESULTS / "timing_audit.csv")
    attempts = pd.read_csv(RESULTS / "timing_audit_attempts.csv")
    assert len(attempts) == layout["audited_attempts"]
    assert len(attempts)-len(audit) == len(earlier)+len(failures)
