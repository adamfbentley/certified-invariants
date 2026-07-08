"""Verification gates as tests. Port plan (Stage 0.1):

- test_spectrum_gate      <- parent gate_b1 (sampled spectrum vs L*S(k))
- test_slope_gate         <- parent gate_b2 (alpha recovery at nu2=0)
- test_kl_fim_gate        <- parent gate_b3 (KL formula vs empirical; FIM vs finite diff)
- test_floor_monotone_U   <- floor nondecreasing in U (methodology #4)
- test_floor_nesting      <- richer class => larger confusion gap
- test_ceiling_leakage    <- any estimator beating its ceiling fails the suite

Until these exist and pass, nothing imported from legacy/ is trusted
(README rule 1).
"""

import pathlib

LEGACY = pathlib.Path(__file__).resolve().parents[1] / "legacy"


def test_legacy_assets_present():
    """The provenance-frozen sources exist (extraction integrity)."""
    for name in [
        "testbed_source.py",
        "estimators_source.py",
        "floor_source.py",
        "multivariate_floor_source.py",
        "baseline_results_exp81.json",
        "testbed_gates_exp81.json",
    ]:
        assert (LEGACY / name).exists(), f"missing legacy asset: {name}"
