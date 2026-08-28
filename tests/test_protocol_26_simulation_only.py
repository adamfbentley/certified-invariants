"""Static gates for the Experiment 26 simulation-only F-18 protocol.

No training. These tests freeze the estimand split: no analytic centering in
the forward pass, no population q-loss during sim, F-18 stays a failure.
"""

from __future__ import annotations

import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROTOCOL_PY = ROOT / "experiments" / "26_simulation_only_3d_close.py"
PROTOCOL_MD = ROOT / "notes" / "PROTOCOL_26_simulation_only_3d_f18.md"
LEDGER = ROOT / "results" / "FAILURE_LEDGER.md"


def _source() -> str:
    return PROTOCOL_PY.read_text(encoding="utf-8")


def test_protocol_script_exists() -> None:
    assert PROTOCOL_PY.is_file()


def test_claim_boundary_is_simulation_only() -> None:
    source = _source()
    assert "CLAIM_BOUNDARY" in source
    assert "simulation-only" in source
    assert "does not retire F-18" in source
    assert "not simulation-only" not in source.split("CLAIM_BOUNDARY", 1)[1][:500]


def test_no_analytic_centering_in_forward_pass() -> None:
    source = _source()
    forbidden = (
        "centered_representation",
        "encoder(mean_feature)",
        "encode(fields) - encoder",
        "mean_feature = ratio",
        "ratio - 1",
        "ratio-1",
    )
    for token in forbidden:
        assert token not in source, f"forbidden centering token: {token}"


def test_no_population_q_values_in_training() -> None:
    source = _source()
    assert "def q_values" not in source
    assert "q_values(" not in source
    # Exp 23-25 retained exact population smooth-max on q_values. Simulated
    # logsumexp on batch q-hat is allowed; the banned object is q_values.
    assert "population smooth-max" not in source.lower() or "No Stage-1 population" in source


def test_signoff_blocks_unsigned_runs() -> None:
    source = _source()
    assert "26_certificates_signoff.json" in source
    assert "UnsignedProtocolError" in source
    assert 'payload.get("signed") is not True' in source
    assert "Q3_population_q_and_centering_forbidden" in source
    assert "Q4_g26_2_5_vs_g26_6_split_confirmed" in source


def test_dimension_and_omega_are_frozen() -> None:
    source = _source()
    assert "BOTTLENECK_DIM = 3" in source
    assert 'omega=1.0' in source
    assert "7D" not in source
    assert "8D" not in source


def test_f18_ledger_still_failure() -> None:
    if not LEDGER.is_file():
        pytest.skip("FAILURE_LEDGER.md not in this tree")
    text = LEDGER.read_text(encoding="utf-8", errors="replace")
    assert "F-18" in text
    row = [line for line in text.splitlines() if line.startswith("| F-18 ")]
    assert row, "F-18 row missing"
    assert "pass" not in row[0].lower() or "failure" in row[0].lower()
    assert "A resolved failure is not rewritten as a pass" in text


@pytest.mark.parametrize(
    ("name", "expected_pass", "boundary_fragment"),
    [
        ("23_answer_key_guided_simulation.json", False, "not simulation-only"),
        ("24_efficient_score_aligned_simulation.json", False, "not simulation-only"),
        ("25_centered_two_timescale_simulation.json", True, "not simulation-only"),
    ],
)
def test_committed_23_25_json_claim_boundary(
    name: str, expected_pass: bool, boundary_fragment: str
) -> None:
    path = ROOT / "results" / name
    if not path.is_file():
        pytest.skip(f"{name} not in this tree")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["pass"] is expected_pass
    assert boundary_fragment in payload["claim_boundary"]
